"""NFW vs flat vs data for a shape-catalogue g_t profile: python scripts/shapes/gt_model_compare.py A209 [stem]"""
import sys, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
import config, shear_cat as SC
from scipy.optimize import minimize_scalar
name = sys.argv[1]; stem = sys.argv[2] if len(sys.argv) > 2 else name
J = json.load(open(config.SHAPES_OUT / f'{stem}_gt.json'))
zl = J['z_l']; R = np.array(J['R_bin']); g = np.array(J['g_t']); e = np.array(J['err'])
H = config.COSMO; rho_c = H.critical_density(zl).to('Msun/Mpc3').value
def nfw(M, c, R):
    r200 = (3 * M / (4 * np.pi * 200 * rho_c)) ** (1 / 3); rs = r200 / c
    dc = 200 / 3 * c ** 3 / (np.log(1 + c) - c / (1 + c)); x = R / rs; rs_ = rho_c * dc * rs
    f = np.where(x < 1, np.arccosh(1 / np.minimum(x, .9999999)) / np.sqrt(np.maximum(1 - x ** 2, 1e-12)),
                 np.arccos(1 / np.maximum(x, 1.0000001)) / np.sqrt(np.maximum(x ** 2 - 1, 1e-12)))
    Sig = 2 * rs_ / (x ** 2 - 1) * (1 - f)
    h = np.log(x / 2) + np.where(x < 1, 1 / np.sqrt(1 - x ** 2) * np.arccosh(1 / x), 1 / np.sqrt(np.maximum(x ** 2 - 1, 1e-12)) * np.arccos(1 / x))
    return Sig, 4 * rs_ * h / x ** 2 - Sig            # Sigma, DeltaSigma
def cDuffy(M): return 5.71 * (M / 2e12) ** -0.084 * (1 + zl) ** -0.47
# <Sigma_crit^-1> from the background selection (photo-z of the galaxies in the tangential catalogue)
from astropy.io import fits
sys.argv = ['x']
sci = None
import numpy as np
# recompute selection quickly
from shapes import clusters
from shapes.analyze_cluster import load_photoz
from scipy.spatial import cKDTree
cl = clusters.CLUSTERS[name]; t = fits.getdata(config.SHAPES_OUT / f'{stem}_shapes.fits', memmap=False)
pz = load_photoz(cl['photoz']); f = np.cos(np.radians(cl['dec']))
d, j = cKDTree(np.c_[pz['ra'] * f, pz['dec']]).query(np.c_[t['ra'] * f, t['dec']])
ok = (t['flags'] == 0) & (d * 3600 < 1) & (pz['odds'][j] >= J['odds']) & (pz['zb'][j] > zl + J['dz'])
zs = pz['zb'][j][ok]; sc = SC.sigcrit_inv(zl, zs); w = np.asarray(t['weight'])[ok]
Dl = SC.d_ang(zl); X, Y = SC.tangent_offsets(np.asarray(t['ra'])[ok], np.asarray(t['dec'])[ok], cl['ra'], cl['dec']); Rg = np.hypot(X, Y) * Dl
edges = np.geomspace(0.3, 2.6, 9); bi = np.clip(np.searchsorted(edges, Rg, side='right') - 1, 0, 7); inb = (Rg >= .3) & (Rg < 2.6)
def model(M, c=None):
    c = cDuffy(M) if c is None else c
    Sg, dS = nfw(M, c, np.maximum(Rg, 0.01)); kap = Sg * sc; gam = dS * sc; gred = gam / (1 - kap)
    return np.array([np.average(gred[inb & (bi == b)], weights=w[inb & (bi == b)]) for b in range(8)])
chi = lambda m: float(np.sum(((g - m) / e) ** 2))
print(f'<sigcrit_inv> weighted mean z_s={np.average(zs,weights=w):.2f}; mean beta-like sc={np.average(sc,weights=w):.3e}')
for M in (5e14, 1e15, 1.5e15, 2e15):
    m = model(M); print(f'NFW M200={M:.1e} c={cDuffy(M):.2f}: g_t=', ' '.join(f'{v:.3f}' for v in m), f' chi2={chi(m):.1f}/8')
rr = minimize_scalar(lambda lm: chi(model(10 ** lm)), bounds=(13.5, 16), method='bounded'); Mb = 10 ** rr.x
# 1-sigma from delta chi2 = 1
grid = np.linspace(13.5, 16, 101); cc = np.array([chi(model(10 ** x)) for x in grid]); ok2 = grid[cc < cc.min() + 1]
m = model(Mb)
print(f'best NFW (Duffy c): M200={Mb:.2e} [{10**ok2.min():.1e},{10**ok2.max():.1e}]  chi2={chi(m):.1f}/7')
fl = np.sum(g / e ** 2) / np.sum(1 / e ** 2); print(f'flat: {fl:.4f}+/-{1/np.sqrt(np.sum(1/e**2)):.4f} chi2={chi(np.full(8, fl)):.1f}/7;  zero: chi2={chi(np.zeros(8)):.1f}/8')
for off in (0.0,):
    pass
# NFW + constant offset
from numpy.linalg import lstsq
for M in (1e15, 1.5e15):
    m = model(M); A = np.c_[m, np.ones(8)] / e[:, None]; co = lstsq(A, g / e, rcond=None)[0]; print(f'M={M:.1e}: amplitude {co[0]:.2f}x model + offset {co[1]:+.4f}; chi2={np.sum((A@co-g/e)**2):.1f}/6')
json.dump(dict(R=R.tolist(), g=g.tolist(), err=e.tolist(), M_best=Mb, M_lo=10 ** ok2.min(), M_hi=10 ** ok2.max(), chi2_nfw_best=chi(model(Mb)),
               chi2_flat=chi(np.full(8, fl)), flat=fl, model_1e15=model(1e15).tolist(), model_1p5e15=model(1.5e15).tolist()), open(config.SHAPES_OUT / f'{stem}_nfw_compare.json', 'w'), indent=1)
