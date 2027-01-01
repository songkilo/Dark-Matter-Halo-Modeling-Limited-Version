"""One-command shape catalogue for a cluster:   python scripts/shapes/run_cluster.py A209 [--jobs 6] [--force] [--tiles N]

Stages (each resumable; outputs cached in config.SHAPES_WORK/<cluster>/, so a rerun skips finished work):
  A  per tile: background, detection, deblending                      -> tile_XX.npz
  B  per tile: star locus; global r_g grid; KSB star moments; PSF fit  -> stars_XX.npz, psf.pkl, outputs/shapes/<cl>_psf_validation.json
  C  per tile: galaxy KSB+ measurement                                 -> gal_XX.npz
  D  merge, WCS, calibration column (data/shapes/calib_<cl>.json if present), weights -> outputs/shapes/<cl>_shapes.fits
Calibration tables are produced by `calibrate.py <cluster>`.  Log: outputs/logs/shapes_<cluster>_<time>.log
"""
import argparse, json, logging, pickle, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
import config
from astropy.io import fits
from astropy.wcs import WCS
from joblib import Parallel, delayed
from shapes import pipeline as pl, ksb, clusters

TILE, PAD = 2048, 96
log = logging.getLogger('shapes')


def setup_logging(cluster):
    config.LOG_DIR.mkdir(parents=True, exist_ok=True)
    fn = config.LOG_DIR / f'shapes_{cluster}_{time.strftime("%Y%m%d_%H%M%S")}.log'
    log.setLevel(logging.INFO)
    log.handlers.clear()
    for h in (logging.FileHandler(fn, encoding='utf-8'), logging.StreamHandler(sys.stdout)):
        h.setFormatter(logging.Formatter('%(asctime)s %(message)s', '%H:%M:%S'))
        log.addHandler(h)
    log.info(f'log file {fn}')


class Setup:
    def __init__(self, name):
        self.name = name
        self.cl = clusters.CLUSTERS[name]
        self.inst = clusters.INSTRUMENTS[self.cl['instrument']]
        self.work = config.SHAPES_WORK / name
        self.work.mkdir(parents=True, exist_ok=True)
        self.out = config.SHAPES_OUT
        self.out.mkdir(parents=True, exist_ok=True)
        ih = self.cl.get('hdu', 0)
        h = fits.getheader(self.cl['image'], ih)
        self.hdr = h
        self.wcs = WCS(h)
        self.ny, self.nx = h['NAXIS2'], h['NAXIS1']
        cd = self.wcs.pixel_scale_matrix                         # deg/pixel
        self.pixscale = float(np.sqrt(abs(np.linalg.det(cd)))) * 3600
        dec0 = np.radians(h['CRVAL2'])
        J = np.array([[cd[0, 0] * np.cos(dec0), cd[0, 1] * np.cos(dec0)], [cd[1, 0], cd[1, 1]]])   # pixel -> (east, north)
        self.O = ksb.orthogonal_part(J)
        fm0 = fits.getheader(self.cl['image'], 0).get('FLUXMAG0')      # HSC coadds: m = -2.5 log10(f/FLUXMAG0)
        self.zp = float(h.get('MAGZP', h.get('ZP', 2.5 * np.log10(fm0) if fm0 else self.inst['zp'])))
        self.params = pl.Params(zp=self.zp, pixscale=self.pixscale,
                                det_fwhm=self.inst['seeing_arcsec'] / self.pixscale)
        self.tiles = []
        for j, y0 in enumerate(range(0, self.ny, TILE)):
            for i, x0 in enumerate(range(0, self.nx, TILE)):
                self.tiles.append(dict(id=len(self.tiles), cx0=x0, cx1=min(x0 + TILE, self.nx), cy0=y0, cy1=min(y0 + TILE, self.ny)))
        for t in self.tiles:
            t['x0'], t['x1'] = max(t['cx0'] - PAD, 0), min(t['cx1'] + PAD, self.nx)
            t['y0'], t['y1'] = max(t['cy0'] - PAD, 0), min(t['cy1'] + PAD, self.ny)

    def read(self, t):
        sl = (slice(t['y0'], t['y1']), slice(t['x0'], t['x1']))
        with fits.open(self.cl['image'], memmap=True) as hd:
            img = np.array(hd[self.cl.get('hdu', 0)].data[sl], dtype=np.float32)
            mh, vh = self.cl.get('mask_hdu'), self.cl.get('var_hdu')       # HSC-style MASK / VARIANCE planes (same file)
            mask = np.array(hd[mh].data[sl]) if mh is not None else None
            var = np.array(hd[vh].data[sl], dtype=np.float32) if vh is not None else None
        bad = ~np.isfinite(img) | (img == 0)
        if mask is not None:
            bits = sum(1 << b for b in self.cl.get('bad_bits', ()))
            bad |= (mask & bits) > 0
        if var is not None:
            okv = np.isfinite(var) & (var > 0)
            bad |= ~okv
            if okv.any():
                bad |= var > 10 * np.median(var[okv])        # very noisy / low-weight pixels (analogue of weight < 0.1 median)
        wp = self.cl.get('weight')
        if wp is not None and Path(wp).exists():
            with fits.open(wp, memmap=True) as hw:
                w = np.array(hw[0].data[t['y0']:t['y1'], t['x0']:t['x1']], dtype=np.float32)
            good = w[w > 0]
            thr = 0.1 * (np.median(good) if good.size else 1)
            bad |= ~(w > thr)
        img[bad] = 0
        return img, bad


def stage_A(S, t, force):
    fn = S.work / f'tile_{t["id"]:02d}.npz'
    if fn.exists() and not force:
        return 'cached'
    img, bad = S.read(t)
    if bad.mean() > 0.7 or (~bad).sum() < 1e5:
        np.savez(fn, empty=True); return 'empty'
    st = pl.prepare_state(img, bad, S.params)
    c = st['cat']
    if c is None:
        np.savez(fn, empty=True); return 'nodet'
    np.savez(fn, empty=False, sub=st['sub'], rms=st['rms'], seg=st['seg'], bad=bad, **{'c_' + k: v for k, v in c.items()})
    return f'{len(c["x"])} objects'


def load_tile(S, t):
    z = np.load(S.work / f'tile_{t["id"]:02d}.npz')
    if bool(z['empty']):
        return None
    st = dict(sub=z['sub'], rms=z['rms'], seg=z['seg'], bad=z['bad'], cat={k[2:]: z[k] for k in z.files if k.startswith('c_')})
    return st


def tile_mode(S, t):
    st = load_tile(S, t)
    if st is None:
        return None
    sel, (mode, sg) = pl.select_stars(st['cat'], S.params)
    return float(mode), int(sel.sum())


def stage_B_stars(S, t, rh_star, rgs, force):
    fn = S.work / f'stars_{t["id"]:02d}.npz'
    if fn.exists() and not force and 'rgs' in np.load(fn).files and np.allclose(np.load(fn)['rgs'], rgs):
        return 'cached'
    st = load_tile(S, t)
    if st is None:
        np.savez(fn, n=0, rgs=rgs); return 'empty'
    c = st['cat']
    # global locus: stars within 3 local-sigma of the *global* r_h mode (tiles may differ slightly)
    sel, (mode, sg) = pl.select_stars(c, S.params)
    sel = sel & (np.abs(c['rh'] - rh_star) < 0.2 * rh_star)
    st['starflag'] = sel
    X = pl.measure_stars(st, sel, rgs, S.params)
    X['x'] = X['x'] + t['x0']; X['y'] = X['y'] + t['y0']
    np.savez(fn, n=len(X['x']), **X)
    return f'{len(X["x"])} stars'


def stage_C(S, t, psf, kap, force):
    fn = S.work / f'gal_{t["id"]:02d}.npz'
    if fn.exists() and not force and fn.stat().st_mtime > (S.work / 'psf.pkl').stat().st_mtime:
        return 'cached'
    st = load_tile(S, t)
    if st is None:
        np.savez(fn, n=0); return 'empty'
    c = st['cat']
    sel, _ = pl.select_stars(c, S.params)
    sel &= np.abs(c['rh'] - psf.rh_star) < 0.2 * psf.rh_star
    st['starflag'] = sel
    # shift coordinates to the full-image frame for the PSF polynomial
    off = (t['x0'], t['y0'])
    class P2:    # PSF wrapper working in tile coordinates
        rgs, rh_star = psf.rgs, psf.rh_star
        @staticmethod
        def predict(x, y, rg): return psf.predict(x + off[0], y + off[1], rg)
    g = pl.measure_galaxies(st, P2, S.params, S.O, kap, S.pixscale)
    xf, yf = c['x'] + t['x0'], c['y'] + t['y0']
    core = (xf >= t['cx0']) & (xf < t['cx1']) & (yf >= t['cy0']) & (yf < t['cy1'])
    d = dict(x=xf, y=yf, flux=c['flux'], rh=c['rh'], peak=c['peak'], area=c['area'])
    d.update(g)
    d = {k: np.asarray(v)[core] for k, v in d.items()}
    pm, _ = psf.predict(d['x'], d['y'], np.full(len(d['x']), psf.rgs[len(psf.rgs) // 2]))
    d['pstar1'], d['pstar2'] = pm[:, 0], pm[:, 1]
    np.savez(fn, n=len(d['x']), **d)
    return f'{len(d["x"])} objects, {(d["flags"] == 0).sum()} usable'


def run(name, jobs=6, force=False, max_tiles=None, noise_kappa_only=False):
    setup_logging(name)
    S = Setup(name)
    log.info(f'{name}: image {S.cl["image"].name} {S.nx}x{S.ny}, pixscale {S.pixscale:.4f}", zp {S.zp}, {len(S.tiles)} tiles, '
             f'O={np.round(S.O, 3).tolist()}')
    tiles = [S.tiles[i] for i in max_tiles] if max_tiles else S.tiles
    t0 = time.time()
    res = Parallel(n_jobs=jobs)(delayed(stage_A)(S, t, force) for t in tiles)
    log.info(f'stage A done ({time.time()-t0:.0f}s): {res}')
    modes = [tile_mode(S, t) for t in tiles]
    mm = np.array([m[0] for m in modes if m is not None and m[1] >= 15])
    if len(mm) == 0:
        raise RuntimeError('no tile with enough stars to define the stellar locus')
    rh_star = float(np.median(mm))
    log.info(f'stellar r_h mode per tile: {np.round(mm, 2).tolist()} -> global {rh_star:.3f} px ({rh_star*S.pixscale:.3f}")')
    rgs = pl.rg_grid(rh_star, S.params)
    res = Parallel(n_jobs=jobs)(delayed(stage_B_stars)(S, t, rh_star, rgs, force) for t in tiles)
    log.info(f'stage B stars ({time.time()-t0:.0f}s): {res}')
    psf_fn = S.work / 'psf.pkl'
    fresh = psf_fn.exists() and all(psf_fn.stat().st_mtime > (S.work / f'stars_{t["id"]:02d}.npz').stat().st_mtime for t in tiles)
    if fresh and not force:
        psf, kap = pickle.load(open(psf_fn, 'rb'))
    else:
        parts = [np.load(S.work / f'stars_{t["id"]:02d}.npz') for t in tiles]
        parts = [p for p in parts if int(p['n']) > 0]
        Sd = {k: np.concatenate([p[k] for p in parts]) for k in ('x', 'y', 'e', 'Psm', 'Psh', 'T', 'snr', 'mag')}
        Sd['rgs'] = rgs
        psf = pl.PSFModel(S.params.psf_order, (S.nx, S.ny), S.params.psf_clip).fit(Sd)
        psf.rh_star = rh_star
        val = psf.validate()
        val.update(rh_star_px=rh_star, rh_star_arcsec=rh_star * S.pixscale, n_tiles=len(tiles))
        # empirical-vs-white noise (correlated-noise factor) from the first non-empty tile
        kaps = []
        for t in tiles:
            st = load_tile(S, t)
            if st is not None:
                kaps.append(pl.noise_kappa(st['sub'], st['seg'], st['bad'], st['rms'])[1])
        kap = (np.array([1.5, 3.0, 6.0]), np.median(np.array(kaps), 0))
        val['noise_kappa'] = kap[1].tolist()
        pickle.dump((psf, kap), open(psf_fn, 'wb'))
        json.dump(val, open(S.out / f'{name}_psf_validation.json', 'w'), indent=1)
        log.info(f'PSF fit: {val["n_used"]}/{val["n_star"]} stars, leave-out residual e1,e2 rms {val["res_e1_rms"]:.4f},'
                 f'{val["res_e2_rms"]:.4f}, <res> {val["res_e1_mean"]:.4f},{val["res_e2_mean"]:.4f}; kappa {np.round(kap[1],2)}')
    res = Parallel(n_jobs=jobs)(delayed(stage_C)(S, t, psf, kap, force) for t in tiles)
    log.info(f'stage C galaxies ({time.time()-t0:.0f}s): {res}')
    out = merge(S, tiles, psf)
    log.info(f'wrote {out} ({time.time()-t0:.0f}s total)')
    return out


def calib_path(name):
    return config.SHAPES_CALIB / f'calib_{name}.json'


def merge(S, tiles, psf):
    from shapes import calib
    parts = [np.load(S.work / f'gal_{t["id"]:02d}.npz') for t in tiles]
    parts = [p for p in parts if int(p['n']) > 0]
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0].files if k != 'n'}
    n = len(d['x'])
    ra, dec = S.wcs.all_pix2world(d['x'] + 0, d['y'] + 0, 0)
    mag = -2.5 * np.log10(np.where(d['flux'] > 0, d['flux'], np.nan)) + S.zp
    size_ratio = d['rh'] / psf.rh_star
    cp = calib_path(S.name)
    if cp.exists():
        tab = json.load(open(cp))['table']
        m_cal = calib.lookup(tab, np.nan_to_num(d['snr'], nan=0), np.nan_to_num(size_ratio, nan=1))
        calibrated = 1
    else:
        log.info(f'WARNING: no calibration table {cp}; sens=1 (UNCALIBRATED)')
        m_cal = np.zeros(n); calibrated = 0
    m_res = np.zeros(n); flags_in = d['flags'].astype(np.int32).copy()
    rp = Path(config.SHAPES_CALIB) / 'hsc_residual.json'
    if getattr(config, 'SHAPES_HSC_RESIDUAL', False) and rp.exists():
        R_ = json.load(open(rp))          # constant residual from the HSC Y3 comparison on S/N >= snr_min galaxies (+ the same S/N cut)
        m_res[:] = R_['m_res']
        flags_in[np.nan_to_num(d['snr'], nan=0) < R_['snr_min']] |= pl.LOWSNR
        log.info(f'HSC residual applied: m_res={R_["m_res"]:+.3f}, S/N >= {R_["snr_min"]}')
    d['flags'] = flags_in
    sens = (1 + m_cal) * (1 + m_res)
    sig_int = S.params.sig_int
    use0 = d['flags'] == 0
    if use0.sum() > 200:     # intrinsic scatter from high-S/N objects: var(g) - <sigma_g^2>
        hi = use0 & (d['snr'] > 25)
        gg = np.concatenate([d['g1'][hi] / sens[hi], d['g2'][hi] / sens[hi]])
        v = np.var(gg) - np.mean(d['sig_g'][hi] ** 2)
        sig_int = float(np.sqrt(max(v, 0.01)))
    sig_tot = np.sqrt(sig_int ** 2 + (d['sig_g'] / 1.0) ** 2)
    w = 1 / sig_tot ** 2
    cols = dict(ra=ra, dec=dec, x=d['x'], y=d['y'], e1=d['g1'], e2=d['g2'], weight=w, sigma_e=sig_tot, sigma_g=d['sig_g'],
                mag=mag, size_arcsec=d['rh'] * S.pixscale, size_ratio=size_ratio, snr=d['snr'], flags=d['flags'].astype(np.int32),
                m_cal=m_cal, m_res=m_res, sens=sens, e1_obs=d['e1o'], e2_obs=d['e2o'], pstar1=d['pstar1'], pstar2=d['pstar2'], rg=d['rg'] * S.pixscale)
    hdr = fits.Header()
    hdr['CLUSTER'] = S.name; hdr['CALIBRD'] = (calibrated, '1 if m(S/N,size) table applied'); hdr['SIGINT'] = (sig_int, 'intrinsic per-comp scatter in weights')
    hdr['PIXSC'] = S.pixscale; hdr['ZP'] = S.zp; hdr['RHSTAR'] = (psf.rh_star * S.pixscale, 'stellar half-light radius arcsec')
    hdr['PIPEVER'] = 'ksb+ v1'
    for k, v in pl.FLAGNAMES.items():
        hdr[f'FLG_{k}'[:8]] = v
    cl = [fits.Column(name=k, format='D' if v.dtype.kind == 'f' else 'J', array=v) for k, v in cols.items()]
    fn = S.out / f'{S.name}_shapes.fits'
    fits.BinTableHDU.from_columns(cl, header=hdr, name='SHAPES').writeto(fn, overwrite=True)
    u = (d['flags'] == 0)
    npix, rmsl = 0, []
    for t in tiles:
        z = np.load(S.work / f'tile_{t["id"]:02d}.npz')
        if bool(z['empty']):
            continue
        sl = (slice(t['cy0'] - t['y0'], t['cy1'] - t['y0']), slice(t['cx0'] - t['x0'], t['cx1'] - t['x0']))
        g = ~z['bad'][sl]
        npix += int(g.sum())
        if g.any():
            rmsl.append(float(np.median(z['rms'][sl][g])))
    area = npix * (S.pixscale / 60) ** 2
    summ = dict(cluster=S.name, n_obj=int(n), n_usable=int(u.sum()), area_arcmin2=area, usable_per_arcmin2=float(u.sum() / area),
                detections_per_arcmin2=float(n / area), rms_pix=float(np.median(rmsl)), rh_star_px=float(psf.rh_star),
                pixscale=S.pixscale, zp=S.zp, sig_int=sig_int, calibrated=bool(calibrated),
                flags={k: int(((d['flags'] & v) > 0).sum()) for k, v in pl.FLAGNAMES.items()})
    json.dump(summ, open(S.out / f'{S.name}_summary.json', 'w'), indent=1)
    log.info(f'{n} objects, {u.sum()} usable (flags==0), usable density {u.sum()/area:.1f}/arcmin2 over {area:.0f} arcmin2 '
             f'(good area); flags: ' + ', '.join(f'{k}={v}' for k, v in summ['flags'].items()))
    return fn



if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cluster')
    ap.add_argument('--jobs', type=int, default=6)
    ap.add_argument('--force', action='store_true', help='recompute all stages')
    ap.add_argument('--tiles', type=lambda s: [int(v) for v in s.split(',')], default=None, help='comma list of tile ids (debug)')
    a = ap.parse_args()
    run(a.cluster, a.jobs, a.force, a.tiles)
