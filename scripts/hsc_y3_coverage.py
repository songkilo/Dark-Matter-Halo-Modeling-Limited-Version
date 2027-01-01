"""HSC Y3 shape-catalogue coverage of the cluster sample (uses compact per-field caches built from the flat files).
Annulus coverage = fraction of 0.25-3 Mpc annulus cells (0.5' grid) containing >=1 catalogue source.
Run: python -P scripts/hsc_y3_coverage.py   -> DM_external/hsc/coverage_hsc_y3.csv"""
import sys, numpy as np, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
import config, shear_cat as SC
CACHE = config.DM_EXT / 'hsc/y3_cache'; OUT = config.DM_EXT / 'hsc/coverage_hsc_y3.csv'
FIELDS = ['XMM', 'GAMA15H', 'HECTOMAP', 'GAMA09H', 'VVDS', 'WIDE12H']
RMIN, RMAX, RMAXC, CAP = 0.25, 3.0, 4.0, 60.0


def coverage(ra, dec, ra0, dec0, z, cell=0.5):
    Dl = SC.d_ang(z); amin_per_mpc = np.degrees(1 / Dl) * 60
    x, y = SC.tangent_offsets(ra, dec, ra0, dec0); Rm = np.hypot(x, y) * Dl
    xa, ya = np.degrees(x) * 60, np.degrees(y) * 60
    rcap = min(RMAXC * amin_per_mpc, CAP)
    sel = np.hypot(xa, ya) < rcap
    # annulus grid
    n = int(np.ceil(RMAX * amin_per_mpc / cell)) + 1
    g = (np.arange(-n, n + 1) + 0.5) * cell
    X, Y = np.meshgrid(g, g); Rg = np.hypot(X, Y) / amin_per_mpc
    ann = (Rg >= RMIN) & (Rg < RMAX)
    ix = np.floor(xa[sel] / cell + n + 1e-9).astype(int); iy = np.floor(ya[sel] / cell + n + 1e-9).astype(int)
    ok = (ix >= 0) & (ix <= 2 * n) & (iy >= 0) & (iy <= 2 * n)
    H = np.zeros_like(X, bool); H[iy[ok], ix[ok]] = True
    return int(sel.sum()), int(((Rm >= RMIN) & (Rm < RMAX)).sum()), float((H & ann).sum() / ann.sum())


if __name__ == '__main__':
    cl = pd.read_csv(ROOT / 'data' / 'shear_coverage.csv')[['name', 'z', 'ra', 'dec']].dropna()
    rows = []
    for f in FIELDS:
        p = CACHE / f'{f}.npz'
        if not p.exists(): continue
        d = np.load(p); ra, dec = d['i_ra'], d['i_dec']
        for _, c in cl.iterrows():
            Dl = SC.d_ang(c.z); rad = min(CAP / 60, np.degrees(RMAXC / Dl))
            if abs(dec.min() - c.dec) > 90: continue
            m = (np.abs(dec - c.dec) < rad * 1.05)
            if not m.any(): continue
            ra_w = np.abs(((ra[m] - c.ra + 180) % 360) - 180) * np.cos(np.radians(c.dec))
            sub = m.copy(); sub[np.where(m)[0]] = ra_w < rad * 1.05
            if sub.sum() == 0: continue
            nc, na, fr = coverage(ra[sub], dec[sub], c.ra, c.dec, c.z)
            rows.append(dict(name=c['name'], z=c.z, field=f, n_4mpc=nc, n_ann=na, ann_cov=fr))
    r = pd.DataFrame(rows); r.to_csv(OUT, index=False)
    print(r[r.ann_cov > 0].to_string() if len(r) else 'no coverage')
