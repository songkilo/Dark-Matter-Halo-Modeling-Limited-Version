"""A209: g_t (R>1.2 Mpc) in 45-deg sectors of azimuth (N through E) for 2001/2010; python scripts/shapes/a209_sectors.py"""
import sys; sys.path.insert(0, 'scripts/shapes'); sys.path.insert(0, 'scripts')
import numpy as np, a209_largeR as A, shear_cat as SC, config
from astropy.io import fits
from scipy.spatial import cKDTree
for stem in ('A209', 'A209_2010'):
    cl = A.clusters.CLUSTERS[stem]; t = fits.getdata(config.SHAPES_OUT / f'{stem}_shapes.fits', memmap=False)
    t = {k: np.asarray(t[k]).astype(t[k].dtype.newbyteorder('=')) for k in t.dtype.names}
    pz = A.load_photoz(cl['photoz']); f = np.cos(np.radians(cl['dec']))
    d, j = cKDTree(np.c_[pz['ra'] * f, pz['dec']]).query(np.c_[t['ra'] * f, t['dec']])
    zb = pz['zb'][j]; sel = (t['flags'] == 0) & (d * 3600 < 1) & (pz['odds'][j] >= .8) & (zb > A.ZL + .15)
    cat = SC.from_table(dict(t, z_phot=zb), 'own_subaru', z_l=A.ZL, mask=sel)
    x, y = SC.tangent_offsets(cat.ra, cat.dec, cl['ra'], cl['dec']); Dl = SC.d_ang(A.ZL); R = np.hypot(x, y) * Dl; phi = np.arctan2(y, x)
    et = -(cat.e1 * np.cos(2 * phi) + cat.e2 * np.sin(2 * phi)); et -= -(cat.c1 * np.cos(2 * phi) + cat.c2 * np.sin(2 * phi))
    ok = (R > 1.2) & (R < 3) & (cat.w > 0); pa = (np.degrees(np.arctan2(x, y)) % 180)  # position angle N->E, mod 180 (axis)
    ws = cat.w * cat.sens
    print(stem, 'g_t R>1.2 by PA (axis mod 180, 45deg bins from N through E): ', end='')
    for lo in (0, 45, 90, 135):
        m = ok & (pa >= lo) & (pa < lo + 45); g = np.sum(cat.w[m] * et[m]) / np.sum(ws[m]); e = np.sqrt(np.sum(cat.w[m] ** 2 * np.var(et[m]))) / np.sum(ws[m])
        print(f'[{lo}-{lo+45}] {g:+.3f}+-{e:.3f} (N={m.sum()})', end=' ')
    print()
