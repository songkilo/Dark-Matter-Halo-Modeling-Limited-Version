"""PURE-PYTHON SMOKE TEST ONLY (no exposure correction, no blank-sky, no point-source mask, no flare cleaning).
Bins 0.5-2 keV events of a downloaded evt2 into an image, builds flat exposure over the ACIS-I footprint, fits beta model.
NOT a result: rc/beta only. Usage: python -P smoke_evt.py <obsid_dir> [z]   (run from outside the data dir)"""
import sys, glob, tempfile, warnings
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sb_profile_fit as S
from astropy.io import fits

d = Path(sys.argv[1]); z = float(sys.argv[2]) if len(sys.argv) > 2 else 0.2
warnings.filterwarnings('ignore')
f = glob.glob(str(d / '*evt2.fits.gz'))[0]
with fits.open(f) as h:
    ev = h[1].data; hd = h[1].header
    e = np.asarray(ev['energy']); x = np.asarray(ev['x'], float); y = np.asarray(ev['y'], float); ccd = np.asarray(ev['ccd_id'])
    cols = {hd[k]: int(k[5:]) for k in hd if k.startswith('TTYPE')}
    nx_, ny_ = cols['x'], cols['y']
    rap, dep = hd[f'TCRVL{nx_}'], hd[f'TCRVL{ny_}']
    cpx, cpy = hd[f'TCRPX{nx_}'], hd[f'TCRPX{ny_}']; cdx, cdy = hd[f'TCDLT{nx_}'], hd[f'TCDLT{ny_}']
    ra0, de0 = hd['RA_TARG'], hd['DEC_TARG']
sel = (e > 500) & (e < 2000) & (ccd <= 3)
x, y = x[sel], y[sel]
b = 2.0
xe = np.arange(x.min(), x.max() + b, b); ye = np.arange(y.min(), y.max() + b, b)
img, _, _ = np.histogram2d(y, x, bins=[ye, xe])
xc = 0.5 * (xe[:-1] + xe[1:]); yc = 0.5 * (ye[:-1] + ye[1:])
X, Y = np.meshgrid(xc, yc)
# tangent-plane approx around reference point
ra = rap + (X - cpx) * cdx / np.cos(np.deg2rad(dep)); dec = dep + (Y - cpy) * cdy
# flat 'exposure' = 1 where events exist in a smoothed footprint (crude chip mask); bkg = flat level from outer 5%
from scipy.ndimage import uniform_filter
foot = uniform_filter(img, 15) > 0
o = S.Obs('smoke', img, foot.astype(float), np.zeros_like(img), ra, dec, (abs(cdx) * b * 3600) ** 2, np.zeros(img.shape, bool))
c = S.find_centre([o], (ra0, de0), 'peak', 100.0 / S.kpc_per_arcsec(z))
rmax = 240.0
pix = S.build_pixels([o], c, rmax)
# flat bkg estimate: counts/area in 200-240 arcsec annulus -> subtract nothing but fit constant term (fc*S_bkg_ref with B=0 -> use B=0 so fc free)
pix.b[:] = 0.0
prof = S.build_profile(pix, rmax, min_counts=40)
prof.S_bkg_ref = float(prof.C[-5:].sum() / prof.Wk[prof.ann >= len(prof.C) - 5].sum())
fit = S.fit_profile(prof, nsteps=1500, burn=500)
kpa = S.kpc_per_arcsec(z)
(rm, re), (bm, be) = S.summarize(fit['rc_arcsec'] * kpa), S.summarize(fit['beta'])
print(f'SMOKE TEST ONLY {d.name}: centre=({c[0]:.4f},{c[1]:.4f}) rmax={prof.edges[-1]:.0f}" nann={len(prof.C)} counts={prof.C.sum():.0f}')
print(f'  rc = {rm:.0f} +- {re:.0f} kpc (z={z}),  beta = {bm:.2f} +- {be:.2f},  cash/dof = {fit["cash"]/fit["dof"]:.2f}')
