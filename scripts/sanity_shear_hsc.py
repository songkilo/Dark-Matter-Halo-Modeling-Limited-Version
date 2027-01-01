"""Sanity: tangential/cross shear (8 log bins, 0.25-3 Mpc) for every HSC Y3 cutout, 4 sign options.
usage: python -P scripts/sanity_shear_hsc.py   -> one summary line per cluster/sign option"""
import sys, itertools
from pathlib import Path
import numpy as np
from astropy.io import fits
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
import config, shear_cat as SC

CUT = config.DM_EXT / 'hsc/cutouts'
for f in sorted(CUT.glob('*.fits')):
    with fits.open(f) as h:
        d, hd = h[1].data, h[1].header
        tab = {k: np.asarray(d[k]).astype(d[k].dtype.newbyteorder('=')) for k in d.columns.names}
    zl, ra0, dec0 = hd['Z_L'], hd['RA0'], hd['DEC0']
    out = []
    for f1, f2 in itertools.product([False, True], [False, True]):
        try:
            cat = SC.from_table(tab, 'hsc', z_l=zl, flip_e1=f1, flip_e2=f2)
            sd = SC.bin_shear(cat, zl, ra0, dec0, rmin=0.25, rmax=3.0, nbins=8)
        except Exception as e:
            out.append(f'{int(f1)}{int(f2)}:ERR {type(e).__name__}'); continue
        ok = np.isfinite(sd.g_t) & (sd.err > 0)
        snr = np.sqrt(np.sum((sd.g_t[ok] / sd.err[ok]) ** 2)) * np.sign(np.sum(sd.g_t[ok] / sd.err[ok] ** 2))
        chi2x = np.sum((sd.g_x[ok] / sd.err[ok]) ** 2) / max(ok.sum(), 1)
        out.append(f'{int(f1)}{int(f2)}: SN {snr:+6.1f} chi2x {chi2x:4.2f}')
        if not (f1 or f2): nsrc = sd.n_sel
    print(f"{hd['CLUSTER'][:22]:22s} z={zl:.2f} n={nsrc:6d} | " + ' | '.join(out))
