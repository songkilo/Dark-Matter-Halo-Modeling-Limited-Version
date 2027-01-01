"""Geometry helpers for spec_T.sh (stdlib + astropy only, so it runs inside the CIAO python as well as outside; no CIAO needed).

  python spec_geom.py params "Abell 1758" [--meta meta.txt --rin-kpc 70 --rout-kpc 500]   -> "ra dec z rin_arcsec rout_arcsec"  (one line)
  python spec_geom.py excl ptsrc.reg out.reg                              -> point-source-only exclusion regions (physical coords)

Annulus: physical 70-500 kpc at the cluster z (Planck18), centred on the coverage-csv position (data/xray_archive_coverage.csv).
Point sources: wavdetect ellipses/circles with semi-major axis < 8 arcsec (physical pixel 0.492 arcsec), as in sb_profile_fit.py;
larger detections are cluster emission and are kept.
"""
import argparse, csv, re, sys
from pathlib import Path
import numpy as np
from astropy.cosmology import Planck18

DATA = Path(__file__).resolve().parent.parent.parent / 'data'
PHYS_PIX_ARCSEC = 0.492
PS_MAX_ARCSEC = 8.0
RIN_KPC, ROUT_KPC = 70.0, 500.0


def norm(s):
    s = s.lower()
    s = s[7:] if s.startswith('result_') else s
    return re.sub(r'[^a-z0-9]', '', s)


def kpc_per_arcsec(z):
    return Planck18.angular_diameter_distance(z).to('kpc').value * np.pi / 648000.0


def annulus_arcsec(z, rin_kpc=RIN_KPC, rout_kpc=ROUT_KPC):
    k = kpc_per_arcsec(z)
    return rin_kpc / k, rout_kpc / k


def _rows(fn):
    with open(DATA / fn, newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def lookup(name, meta=None):
    """(ra, dec, z): coverage csv position, else RA_TARG/DEC_TARG from meta.txt; z from coverage csv, else gas_beta_params.csv."""
    ra = dec = z = None
    for r in _rows('xray_archive_coverage.csv'):
        if norm(r['name']) == norm(name):
            ra, dec, z = float(r['ra']), float(r['dec']), float(r['z'])
    if z is None:
        for r in _rows('gas_beta_params.csv'):
            if norm(r['name']) == norm(name):
                z = float(r['z'])
    if ra is None:
        for r in _rows('shear_coverage.csv'):
            if norm(r['name']) == norm(name):
                ra, dec = float(r['ra']), float(r['dec'])
                z = z if z is not None else float(r['z'])
    if ra is None and meta and Path(meta).exists():
        kv = dict(ln.split('=', 1) for ln in Path(meta).read_text().splitlines() if '=' in ln)
        ra, dec = float(kv['RA_TARG']), float(kv['DEC_TARG'])
    if None in (ra, dec, z):
        raise KeyError(f'{name}: need z (coverage/gas_beta_params csv) and a position (coverage csv or meta.txt)')
    return ra, dec, z


def point_source_regions(text, ps_max_arcsec=PS_MAX_ARCSEC):
    """Filter CIAO region text: keep (as lines) only compact ellipse/circle regions."""
    out = []
    for ln in text.splitlines():
        m = re.match(r'\s*([-!]?)(ellipse|circle)\(([^)]*)\)', ln)
        if not m or m.group(1) == '-':
            continue
        p = [float(v) for v in m.group(3).replace(' ', '').split(',')]
        a = p[2]; b = p[3] if m.group(2) == 'ellipse' else p[2]
        if max(a, b) * PHYS_PIX_ARCSEC <= ps_max_arcsec:
            out.append(ln.strip())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['params', 'excl']); ap.add_argument('a'); ap.add_argument('b', nargs='?')
    ap.add_argument('--meta'); ap.add_argument('--rin-kpc', type=float, default=RIN_KPC); ap.add_argument('--rout-kpc', type=float, default=ROUT_KPC)
    a = ap.parse_args()
    if a.cmd == 'params':
        ra, dec, z = lookup(a.a, a.meta)
        ri, ro = annulus_arcsec(z, a.rin_kpc, a.rout_kpc)
        print(f'{ra:.6f} {dec:.6f} {z:.5f} {ri:.2f} {ro:.2f}')
    else:
        lines = point_source_regions(Path(a.a).read_text())
        Path(a.b).write_text('\n'.join(lines) + ('\n' if lines else ''))
        print(len(lines))


if __name__ == '__main__':
    main()
