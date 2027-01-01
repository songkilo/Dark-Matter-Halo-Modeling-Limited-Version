"""Resumable fetcher: processed CFHT MegaPipe stacks (CADC) for own-shear clusters.

For each cluster in data/shear_coverage.csv whose route is 'own measurement':
  1. compute 3 Mpc angular radius (Planck18 flat LCDM, H0=67.66, Om=0.30966)
  2. query CAOM2 (CADC TAP) for CFHTMEGAPIPE science+weight planes covering the circle
  3. choose the deepest of i / r / g (tile containing the centre, max exposure)
  4. read each tile's FITS header (first 28.8 kB via HTTP Range), derive the pixel
     bounding box of the 3 Mpc circle, download only that box via the CADC
     pixel cutout  ?cutout=[x1:x2,y1:y2]  (science + weight)
  5. write manifest rows (one per downloaded file) with FWHM, exposure, depth, coverage

Usage (run with python -I):
  python -I fetch_own_imaging.py --plan            # sizes only, no image download
  python -I fetch_own_imaging.py                   # download (resumable)
  python -I fetch_own_imaging.py --only A750       # one cluster
Files go to DM_external/own_imaging/<cluster>/ (never in the repo).
"""
import argparse, csv, json, logging, math, os, re, sys, time
import concurrent.futures as cf
import requests
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config

ROOT = (config.DM_EXT / 'own_imaging').as_posix()
REPO_CSV = (config.DATA_DIR / 'shear_coverage.csv').as_posix()
PUB = 'https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/data/pub/CFHTSG/'
TAP = 'https://ws.cadc-ccda.hia-iha.nrc-cnrc.gc.ca/argus/sync'
MANIFEST = os.path.join(ROOT, 'manifest.csv')
PLAN = os.path.join(ROOT, 'plan.json')
LOG = os.path.join(ROOT, 'fetch.log')
OM, H0, C_KMS = 0.30966, 67.66, 299792.458
DUPLICATES = {'MACS J0018.5+1626'}  # same cluster as CL0016+1609 (see README)
BANDS = ('i', 'r', 'g')
COLS = ['cluster', 'z', 'band', 'source', 'url', 'file', 'bytes', 'fwhm', 'exptime',
        'radius_Mpc_covered', 'status', 'pixscale_arcsec', 'zp_source', 'depth_ml5sig_mag',
        'n_tiles', 'notes']

log = logging.getLogger('fetch')
S = requests.Session()
S.headers['User-Agent'] = 'dm-research-fetch/1.0'


# ---------------- cosmology / geometry ----------------
def d_ang_mpc(z, n=2000):
    """Flat LCDM comoving-distance integral (trapezoid) -> angular diameter distance [Mpc]."""
    zs = [z * i / n for i in range(n + 1)]
    f = [1.0 / math.sqrt(OM * (1 + t) ** 3 + (1 - OM)) for t in zs]
    dc = (C_KMS / H0) * sum((f[i] + f[i + 1]) * (zs[i + 1] - zs[i]) / 2 for i in range(n))
    return dc / (1 + z)


def proj(ra0, dec0, ra, dec):
    """Gnomonic (TAN) projection; returns (xi, eta) in degrees."""
    a0, d0, a, d = map(math.radians, (ra0, dec0, ra, dec))
    da = a - a0
    c = math.sin(d0) * math.sin(d) + math.cos(d0) * math.cos(d) * math.cos(da)
    xi = math.cos(d) * math.sin(da) / c
    eta = (math.cos(d0) * math.sin(d) - math.sin(d0) * math.cos(d) * math.cos(da)) / c
    return math.degrees(xi), math.degrees(eta)


def deproj(ra0, dec0, xi, eta):
    """Inverse TAN projection; xi, eta in degrees; returns (ra, dec) in degrees."""
    x, y = math.radians(xi), math.radians(eta)
    a0, d0 = math.radians(ra0), math.radians(dec0)
    rho = math.hypot(x, y)
    if rho == 0:
        return ra0, dec0
    c = math.atan(rho)
    dec = math.asin(math.cos(c) * math.sin(d0) + y * math.sin(c) * math.cos(d0) / rho)
    ra = a0 + math.atan2(x * math.sin(c), rho * math.cos(d0) * math.cos(c) - y * math.sin(d0) * math.sin(c))
    return math.degrees(ra) % 360, math.degrees(dec)


# ---------------- FITS header ----------------
def parse_header(raw):
    hdr = {}
    for i in range(0, len(raw) - 79, 80):
        card = raw[i:i + 80].decode('ascii', 'replace')
        key = card[:8].strip()
        if key == 'END':
            break
        if card[8:10] != '= ':
            continue
        val = card[10:].split('/')[0].strip()
        if val.startswith("'"):
            hdr[key] = val.strip("'").strip()
            continue
        try:
            hdr[key] = float(val) if ('.' in val or 'E' in val.upper()) else int(val)
        except ValueError:
            hdr[key] = val
    return hdr


class Tile:
    def __init__(self, name, hdr):
        self.name = name
        self.nx, self.ny = int(hdr['NAXIS1']), int(hdr['NAXIS2'])
        self.ra0, self.dec0 = float(hdr['CRVAL1']), float(hdr['CRVAL2'])
        self.rp1, self.rp2 = float(hdr['CRPIX1']), float(hdr['CRPIX2'])
        a, b = float(hdr['CD1_1']), float(hdr.get('CD1_2', 0.0))
        c, d = float(hdr.get('CD2_1', 0.0)), float(hdr['CD2_2'])
        det = a * d - b * c
        self.inv = (d / det, -b / det, -c / det, a / det)
        self.pixscale = abs(a) * 3600.0 if b == 0 else math.sqrt(abs(det)) * 3600.0
        self.hdr = hdr

    def pix(self, ra, dec):
        xi, eta = proj(self.ra0, self.dec0, ra, dec)
        i11, i12, i21, i22 = self.inv
        return self.rp1 + i11 * xi + i12 * eta, self.rp2 + i21 * xi + i22 * eta

    def covers(self, ra, dec):
        x, y = self.pix(ra, dec)
        return 0.5 <= x <= self.nx + 0.5 and 0.5 <= y <= self.ny + 0.5

    def box(self, ra0, dec0, r_deg, n=720):
        xs, ys = [], []
        for k in range(n):
            t = 2 * math.pi * k / n
            ra, dec = deproj(ra0, dec0, r_deg * math.cos(t), r_deg * math.sin(t))
            x, y = self.pix(ra, dec)
            xs.append(x)
            ys.append(y)
        x1 = max(1, int(math.floor(min(xs))) - 2)
        x2 = min(self.nx, int(math.ceil(max(xs))) + 2)
        y1 = max(1, int(math.floor(min(ys))) - 2)
        y2 = min(self.ny, int(math.ceil(max(ys))) + 2)
        if x2 < x1 or y2 < y1:
            return None
        return x1, x2, y1, y2


def fetch_header(name):
    r = S.get(PUB + name, headers={'Range': 'bytes=0-28799'}, timeout=120, allow_redirects=True)
    if r.status_code not in (200, 206):
        raise RuntimeError(f'header HTTP {r.status_code} for {name}')
    return parse_header(r.content[:28800])


# ---------------- CAOM2 query ----------------
def caom_planes(ra, dec, r_deg):
    q = (f"SELECT p.planeID, p.energy_bandpassName AS band, p.time_exposure AS texp, "
         f"a.uri, a.productType FROM caom2.Plane p "
         f"JOIN caom2.Observation o ON p.obsID=o.obsID JOIN caom2.Artifact a ON a.planeID=p.planeID "
         f"WHERE o.collection='CFHTMEGAPIPE' AND INTERSECTS(CIRCLE('ICRS',{ra},{dec},{r_deg}),"
         f"p.position_bounds)=1 AND a.productType IN ('science','weight')")
    r = S.get(TAP, params={'REQUEST': 'doQuery', 'LANG': 'ADQL', 'FORMAT': 'csv', 'QUERY': q}, timeout=300)
    r.raise_for_status()
    import csv as _csv, io
    rows = list(_csv.DictReader(io.StringIO(r.text)))
    planes = {}
    for x in rows:
        pid = x['planeID']
        p = planes.setdefault(pid, {'band': x['band'], 'texp': float(x['texp'] or 0), 'sci': None, 'wgt': None})
        fname = x['uri'].split('/')[-1]
        if x['productType'] == 'science':
            p['sci'] = fname
        else:
            p['wgt'] = fname
    return planes


def band_letter(b):
    return b.split('.')[0] if '.' in b else b


def make_plan(cluster, z, ra, dec):
    dA = d_ang_mpc(z)
    r3_deg = math.degrees(3.0 / dA)
    planes = caom_planes(ra, dec, round(r3_deg, 4))
    out = {'cluster': cluster, 'z': z, 'r3_deg': r3_deg, 'dA_mpc': dA, 'bands': {}}
    for band in BANDS:
        tiles = [p for p in planes.values() if band_letter(p['band']) == band and p['sci'] and p['wgt']]
        if not tiles:
            continue
        cen = [p for p in tiles]  # tiles intersecting 3 Mpc circle (CAOM already filtered)
        out['bands'][band] = {'n_tiles': len(cen), 'max_texp': max(t['texp'] for t in cen),
                              'tiles': cen}
    return out


def choose_band(evals):
    """evals: band -> {'cov': covered radius Mpc, 'depth': EXPTIME of tile holding the centre}.
    Rank by covered radius (rounded to 0.1 Mpc), then depth; prefer i within 20 % of the best depth."""
    if not evals:
        return None
    best = max(evals, key=lambda b: (round(evals[b]['cov'], 1), evals[b]['depth']))
    bk = (round(evals[best]['cov'], 1), evals[best]['depth'])
    if 'i' in evals:
        ik = (round(evals['i']['cov'], 1), evals['i']['depth'])
        if ik[0] >= bk[0] and ik[1] >= 0.8 * bk[1]:
            return 'i'
    return best


def tile_jobs(cluster, z, ra, dec, band, tiles, r3_deg):
    jobs, headers = [], []
    for t in tiles:
        hdr = fetch_header(t['sci'])
        tile = Tile(t['sci'], hdr)
        box = tile.box(ra, dec, r3_deg)
        if box is None:
            continue
        x1, x2, y1, y2 = box
        jobs.append({'sci': t['sci'], 'wgt': t['wgt'], 'box': box, 'texp': t['texp'],
                     'fwhm': hdr.get('FINALIQ'), 'exptime': hdr.get('EXPTIME'),
                     'pixscale': tile.pixscale, 'zp': hdr.get('PHOTZP'),
                     'depth': hdr.get('ML_5SIGA'), 'nx': tile.nx, 'ny': tile.ny,
                     'tile': tile})
    return jobs


def coverage_radius(jobs, ra, dec, r3_mpc, dA):
    """Largest radius (Mpc, <= r3) whose full circle is inside the union of tile footprints."""
    r = r3_mpc
    while r >= 0.1:
        rdeg = math.degrees(r / dA)
        ok = True
        for k in range(72):
            t = 2 * math.pi * k / 72
            p_ra, p_dec = deproj(ra, dec, rdeg * math.cos(t), rdeg * math.sin(t))
            if not any(j['tile'].covers(p_ra, p_dec) for j in jobs):
                ok = False
                break
        if ok:
            return round(r, 3)
        r -= 0.05
    return 0.0


def estimate_bytes(job, kind):
    x1, x2, y1, y2 = job['box']
    return (x2 - x1 + 1) * (y2 - y1 + 1) * 4 + 2880 * 3


def cutout_url(name, box):
    x1, x2, y1, y2 = box
    ext = "[1]" if name.endswith(".fz") else ""   # tile-compressed weights need the HDU index (else HTTP 500)
    return f"{PUB}{name}?cutout={ext}[{x1}:{x2},{y1}:{y2}]"


def download(name, box, dest, expect_w, expect_h):
    """Download one pixel cutout; verify NAXIS, resume-safe via .part file."""
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        return os.path.getsize(dest), 'exists'
    part = dest + '.part'
    for attempt in range(4):
        try:
            with S.get(cutout_url(name, box), stream=True, timeout=(60, 900), allow_redirects=True) as r:
                if r.status_code != 200:
                    raise RuntimeError(f'HTTP {r.status_code}')
                with open(part, 'wb') as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            with open(part, 'rb') as f:
                head = f.read(2880)
            if not head.startswith(b'SIMPLE'):
                raise RuntimeError('not FITS: ' + head[:60].decode('ascii', 'replace'))
            h = parse_header(head)
            if h.get('NAXIS1') != expect_w or h.get('NAXIS2') != expect_h:
                raise RuntimeError(f"NAXIS mismatch {h.get('NAXIS1')}x{h.get('NAXIS2')} vs {expect_w}x{expect_h}")
            os.replace(part, dest)
            return os.path.getsize(dest), 'ok'
        except Exception as e:
            log.warning('download %s attempt %d failed: %s', name, attempt + 1, str(e)[:200])
            time.sleep(10 * (attempt + 1))
    return 0, 'failed'


def load_clusters(only=None):
    rows = []
    with open(REPO_CSV, encoding='utf-8') as f:
        for x in csv.DictReader(f):
            if not x['recommended_route'].startswith('own'):
                continue
            if x['name'] in DUPLICATES:
                continue
            if only and x['name'] != only:
                continue
            rows.append(x)
    return rows


def safe(name):
    return re.sub(r'[^A-Za-z0-9+.-]+', '_', name).strip('_')


def write_manifest(rows):
    with open(MANIFEST + '.tmp', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, '') for c in COLS})
    os.replace(MANIFEST + '.tmp', MANIFEST)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--plan', action='store_true', help='compute plan and sizes only')
    ap.add_argument('--only', default=None)
    ap.add_argument('--cap-gb', type=float, default=3.0, help='defer clusters whose 3 Mpc boxes exceed this')
    ap.add_argument('--workers', type=int, default=2)
    args = ap.parse_args()

    os.makedirs(ROOT, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s',
                        handlers=[logging.FileHandler(LOG, encoding='utf-8'), logging.StreamHandler(sys.stdout)])

    clusters = load_clusters(args.only)
    log.info('clusters to process: %d', len(clusters))

    plans = {}
    for x in clusters:
        name, z, ra, dec = x['name'], float(x['z']), float(x['ra']), float(x['dec'])
        try:
            plan = make_plan(name, z, ra, dec)
            evals, per_band = {}, {}
            for b in plan['bands']:
                jobs_b = tile_jobs(name, z, ra, dec, b, plan['bands'][b]['tiles'], plan['r3_deg'])
                cov_b = coverage_radius(jobs_b, ra, dec, 3.0, plan['dA_mpc']) if jobs_b else 0.0
                centre = [j for j in jobs_b if j['tile'].covers(ra, dec)]
                depth_b = max((j['exptime'] or 0) for j in centre) if centre else 0.0
                evals[b] = {'cov': cov_b, 'depth': depth_b}
                per_band[b] = jobs_b
            band = choose_band(evals)
            if band is None:
                plans[name] = {'cluster': name, 'z': z, 'ra': ra, 'dec': dec, 'band': None,
                               'r3_deg': plan['r3_deg'], 'dA_mpc': plan['dA_mpc'], 'jobs': []}
                log.info('%s: no CFHTMEGAPIPE i/r/g stack', name)
                continue
            jobs = per_band[band]
            total = sum(estimate_bytes(j, 'sci') + estimate_bytes(j, 'wgt') for j in jobs)
            cov = evals[band]['cov']
            plans[name] = {'cluster': name, 'z': z, 'ra': ra, 'dec': dec, 'band': band,
                           'r3_deg': plan['r3_deg'], 'dA_mpc': plan['dA_mpc'], 'jobs': jobs,
                           'est_bytes': total, 'cov_mpc': cov}
            log.info('%s z=%.3f band=%s R3=%.3fdeg tiles=%d est=%.2f GB covR=%.2f Mpc fwhm=%s',
                     name, z, band, plan['r3_deg'], len(jobs), total / 1e9, cov,
                     jobs[0]['fwhm'] if jobs else None)
        except Exception as e:
            log.error('%s: planning failed: %s', name, str(e)[:200])
            plans[name] = {'cluster': name, 'z': z, 'band': None, 'error': str(e)[:200], 'jobs': []}

    summary = {k: {kk: vv for kk, vv in v.items() if kk != 'jobs'} | {'n_jobs': len(v.get('jobs', []))}
               for k, v in plans.items()}
    with open(PLAN, 'w', encoding='utf-8') as f:
        json.dump(summary, f, indent=1, default=str)
    tot = sum(v.get('est_bytes', 0) for v in plans.values())
    log.info('TOTAL estimated download: %.2f GB across %d clusters', tot / 1e9, sum(1 for v in plans.values() if v.get('jobs')))
    if args.plan:
        return

    # ---- download ----
    manifest_rows = []
    tasks = []
    for name, p in plans.items():
        if p.get('jobs') and p.get('cov_mpc', 0) == 0:
            manifest_rows.append({'cluster': name, 'z': p['z'], 'band': p['band'], 'source': 'CFHT MegaPipe (CADC)',
                                  'status': 'no_tile_at_centre', 'notes': 'stack tiles do not contain cluster centre'})
            continue
        if not p.get('jobs'):
            manifest_rows.append({'cluster': name, 'z': p['z'], 'band': '', 'source': 'CFHT MegaPipe (CADC)',
                                  'status': 'no_processed_stack', 'notes': p.get('error', 'raw frames only in CADC (no MegaPipe i/r/g stack)')})
            continue
        if p['est_bytes'] / 1e9 > args.cap_gb:
            manifest_rows.append({'cluster': name, 'z': p['z'], 'band': p['band'], 'source': 'CFHT MegaPipe (CADC)',
                                  'status': 'deferred_size', 'bytes': p['est_bytes'],
                                  'notes': f"est {p['est_bytes']/1e9:.2f} GB > cap {args.cap_gb} GB; needs approval"})
            continue
        cdir = os.path.join(ROOT, safe(name))
        os.makedirs(cdir, exist_ok=True)
        for j in p['jobs']:
            x1, x2, y1, y2 = j['box']
            w, h = x2 - x1 + 1, y2 - y1 + 1
            for kind, nm in (('sci', j['sci']), ('wgt', j['wgt'])):
                tasks.append((p, j, kind, nm, w, h, cdir))

    def run(task):
        p, j, kind, nm, w, h, cdir = task
        dest = os.path.join(cdir, f"{safe(nm)}_x{j['box'][0]}-{j['box'][1]}_y{j['box'][2]}-{j['box'][3]}.fits")
        size, st = download(nm, j['box'], dest, w, h)
        return p, j, kind, nm, dest, size, st, (cutout_url(nm, j['box']))

    results = []
    with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(run, tasks):
            p, j, kind, nm, dest, size, st, url = res
            log.info('%s %s %s %s %.1f MB', p['cluster'], p['band'], kind, st, size / 1e6)
            results.append(res)

    for p in plans.values():
        if not p.get('jobs') or p['est_bytes'] / 1e9 > args.cap_gb:
            continue
        for j in p['jobs']:
            sci = [r for r in results if r[0] is p and r[1] is j and r[2] == 'sci']
            wgt = [r for r in results if r[0] is p and r[1] is j and r[2] == 'wgt']
            for kind, rr in (('sci', sci), ('wgt', wgt)):
                if not rr:
                    continue
                _, _, _, nm, dest, size, st, url = rr[0]
                manifest_rows.append({
                    'cluster': p['cluster'], 'z': p['z'], 'band': p['band'],
                    'source': 'CFHT MegaPipe stack (CADC, ' + ('science' if kind == 'sci' else 'weight') + ')',
                    'url': url, 'file': os.path.relpath(dest, ROOT).replace('\\', '/'),
                    'bytes': size, 'fwhm': round(j['fwhm'], 3) if j['fwhm'] else '',
                    'exptime': j['exptime'] or '', 'radius_Mpc_covered': p['cov_mpc'],
                    'status': st if st != 'exists' else 'ok', 'pixscale_arcsec': round(j['pixscale'], 4),
                    'zp_source': f"header PHOTZP={j['zp']}", 'depth_ml5sig_mag': j['depth'],
                    'n_tiles': len(p['jobs']), 'notes': f"tile {nm}; box x{j['box']} y{j['box']}"})
    write_manifest(manifest_rows)
    done = sum(r[5] for r in results if r[6] in ('ok', 'exists'))
    log.info('DONE. downloaded %.2f GB; failures=%d', done / 1e9, sum(1 for r in results if r[6] == 'failed'))


if __name__ == '__main__':
    main()
