"""Combined g_t (R>1.0 Mpc) for foreground+member (z_b<z_l+0.05) vs background galaxies, per epoch: a lensing signal must vanish for the former."""
import sys, numpy as np
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
import config, shear_cat as SC
from astropy.io import fits
from scipy.spatial import cKDTree
from shapes import clusters
from shapes.analyze_cluster import load_photoz
for stem in sys.argv[1:]:
    cl = clusters.CLUSTERS[stem]; zl = cl['z']; t = fits.getdata(config.SHAPES_OUT / f'{stem}_shapes.fits', memmap=False)
    t = {k: np.asarray(t[k]).astype(t[k].dtype.newbyteorder('=')) for k in t.dtype.names}
    pz = load_photoz(cl['photoz']); f = np.cos(np.radians(cl['dec']))
    d, j = cKDTree(np.c_[pz['ra'] * f, pz['dec']]).query(np.c_[t['ra'] * f, t['dec']]); mt = d * 3600 < 1
    zb = np.where(mt, pz['zb'][j], np.nan); od = np.where(mt, pz['odds'][j], 0)
    X, Y = SC.tangent_offsets(t['ra'], t['dec'], cl['ra'], cl['dec']); Dl = SC.d_ang(zl); R = np.hypot(X, Y) * Dl; phi = np.arctan2(Y, X)
    et = -(t['e1'] * np.cos(2 * phi) + t['e2'] * np.sin(2 * phi)); ex = t['e1'] * np.sin(2 * phi) - t['e2'] * np.cos(2 * phi)
    base = (t['flags'] == 0) & mt
    for lab, m in (('bg zb>zl+0.15 odds>=.8', base & (od >= .8) & (zb > zl + .15)), ('fg+member zb<zl+0.05 odds>=.8', base & (od >= .8) & (zb < zl + .05)),
                   ('fg+member zb<zl+0.05 any odds', base & (zb < zl + .05)), ('fg only zb<zl-0.05', base & (od >= .5) & (zb < zl - .05))):
        for rlo, rhi in ((0.3, 1.0), (1.0, 3.0)):
            s = m & (R >= rlo) & (R < rhi); w = t['weight'][s]; sg = t['sigma_e'][s]; den = np.sum(w * t['sens'][s])
            g = np.sum(w * et[s]) / den; gx = np.sum(w * ex[s]) / den; e = np.sqrt(np.sum(w ** 2 * sg ** 2)) / den
            print(f'{stem:10s} {lab:32s} R {rlo}-{rhi}: N={s.sum():6d} g_t={g:+.4f} g_x={gx:+.4f} +/-{e:.4f}')
