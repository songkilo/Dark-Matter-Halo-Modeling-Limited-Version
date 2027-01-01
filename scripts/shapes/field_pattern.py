"""Field-centred pattern tests (astrometric distortion vs Gaia, PSF tangential residual, empirical leakage).
python scripts/shapes/field_pattern.py A209 [gaia_csv]  -> prints summaries, writes outputs/shapes/<cl>_fieldpattern.json"""
import json, sys, pickle
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
import config, shear_cat as SC
from astropy.io import fits
from astropy.wcs import WCS
from scipy.spatial import cKDTree
from shapes import clusters
from shapes.pipeline import _basis

name = sys.argv[1] if len(sys.argv) > 1 else 'A209'
cl = clusters.CLUSTERS[name]; z_l = cl['z']
Dl = SC.d_ang(z_l)
work = config.SHAPES_WORK / name
hdr = fits.getheader(cl['image'], cl.get('hdu', 0)); w = WCS(hdr)
nx, ny = hdr['NAXIS1'], hdr['NAXIS2']
pix = float(np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix)))) * 3600
xc, yc = nx / 2, ny / 2
EDGES = np.geomspace(0.3, 2.6, 9)
out = {}


def rbin(x, y):
    X, Y = (x - xc) * pix / 206265 * Dl, (y - yc) * pix / 206265 * Dl      # Mpc from image centre (tangent approx)
    return X, Y


def binned(R, v, edges=EDGES, wgt=None):
    b = np.searchsorted(edges, R, side='right') - 1
    m = []; e = []; n = []
    for i in range(len(edges) - 1):
        s = b == i
        n.append(int(s.sum()))
        if s.sum() < 3: m.append(np.nan); e.append(np.nan); continue
        m.append(float(v[s].mean())); e.append(float(v[s].std() / np.sqrt(s.sum())))
    return np.array(m), np.array(e), np.array(n)


def fmt(a, p=3): return ' '.join(f'{v:+.{p}f}' for v in a)


# ---------------- stars
psf, kap = pickle.load(open(work / 'psf.pkl', 'rb'))
S = psf.S; ref = len(psf.rgs) // 2
sx, sy = S['x'], S['y']; good = psf.good
e = S['e'][:, ref, :]
B = _basis(sx, sy, psf.order, psf.size)
# leave-out residual (5-fold) of observed star e
idx = np.where(good)[0]; rng = np.random.default_rng(0); perm = rng.permutation(idx)
res = np.zeros((len(sx), 2))
for f in range(5):
    te = perm[f::5]; tr = np.setdiff1d(idx, te)
    c = np.linalg.lstsq(B[tr], e[tr], rcond=None)[0]
    res[te] = e[te] - B[te] @ c
X, Y = rbin(sx, sy); R = np.hypot(X, Y); phi = np.arctan2(Y, X)
c2, s2 = np.cos(2 * phi), np.sin(2 * phi)
et = -(e[:, 0] * c2 + e[:, 1] * s2); ex = e[:, 0] * s2 - e[:, 1] * c2
rt = -(res[:, 0] * c2 + res[:, 1] * s2); rx = res[:, 0] * s2 - res[:, 1] * c2
print(f'{name} stars: {len(sx)} ({good.sum()} good); R from image centre, bins {EDGES.round(2).tolist()}')
for lab, v in (('star e_t (data)', et), ('star e_x', ex), ('PSF-resid e_t (leave-out)', rt), ('PSF-resid e_x', rx)):
    m, er, n = binned(R[good], v[good])
    print(f'{lab:28s}', fmt(m), '| err', ' '.join(f'{x:.3f}' for x in er), '| N', n.tolist())
    out[lab] = dict(m=m.tolist(), err=er.tolist(), n=n.tolist())
# model star e_t (the PSF model prediction itself at star positions)
mod = B @ np.linalg.lstsq(B[good], e[good], rcond=None)[0]
mt = -(mod[:, 0] * c2 + mod[:, 1] * s2)
m, er, n = binned(R[good], mt[good]); print(f'{"PSF-model e_t":28s}', fmt(m)); out['model e_t'] = m.tolist()

# ---------------- galaxies: empirical alpha and implied leakage
tab = fits.getdata(config.SHAPES_OUT / f'{name}_shapes.fits', memmap=False)
t = {k: np.asarray(tab[k]).astype(tab[k].dtype.newbyteorder('=')) for k in tab.dtype.names}
u = t['flags'] == 0
gx_, gy_ = t['x'][u], t['y'][u]
ps = np.c_[t['pstar1'][u], t['pstar2'][u]]; ge = np.c_[t['e1'][u], t['e2'][u]]; go = np.c_[t['e1_obs'][u], t['e2_obs'][u]]
wgt = t['weight'][u]
print('gal usable', u.sum())
for lab, E in (('corrected e', ge), ('observed e', go)):
    a = [];
    for k in range(2):
        A = np.c_[ps[:, k], np.ones(len(ps))]
        W = wgt
        coef = np.linalg.solve(A.T @ (A * W[:, None]), A.T @ (W * E[:, k]))
        cov = np.linalg.inv(A.T @ (A * W[:, None])) * np.mean(W * (E[:, k] - A @ coef) ** 2) / np.mean(W)
        a.append((coef[0], np.sqrt(cov[0, 0])))
    print(f'empirical alpha ({lab} vs p*): e1 {a[0][0]:+.3f}+-{a[0][1]:.3f}  e2 {a[1][0]:+.3f}+-{a[1][1]:.3f}')
    out['alpha_' + lab] = a
Xg, Yg = rbin(gx_, gy_); Rg = np.hypot(Xg, Yg); pg = np.arctan2(Yg, Xg)
cg, sg = np.cos(2 * pg), np.sin(2 * pg)
pt = -(ps[:, 0] * cg + ps[:, 1] * sg)     # tangential component of the PSF anisotropy p* at galaxy positions
et_g = -(ge[:, 0] * cg + ge[:, 1] * sg)
m, er, n = binned(Rg, pt); print(f'{"gal <p*_t> (image centre)":28s}', fmt(m, 4)); out['pstar_t'] = m.tolist()
# empirical alpha from the tangential component only
A = np.c_[pt, np.ones(len(pt))]
coef = np.linalg.solve(A.T @ (A * wgt[:, None]), A.T @ (wgt * et_g)); print(f'alpha from tangential comp. {coef[0]:+.3f}')
out['alpha_t'] = float(coef[0])
for al in (0.0, 0.05, 0.1, 0.2):
    print(f'  leakage alpha={al:.2f} x <p*_t>:', fmt(al * m, 4))

# ---------------- Gaia astrometry
gcsv = sys.argv[2] if len(sys.argv) > 2 else str(config.SHAPES_WORK / f'gaia_{name}.csv')
import pandas as pd
G = pd.read_csv(gcsv)
G = G[(G.ruwe < 1.4) & (G.phot_g_mean_mag < 20.5)]
ra, dec = w.wcs_pix2world(sx, sy, 0)
f = np.cos(np.radians(cl['dec']))
d, j = cKDTree(np.c_[G.ra.values * f, G.dec.values]).query(np.c_[ra * f, dec])
ok = d * 3600 < 1.0
print(f'Gaia match {ok.sum()}/{len(sx)} stars')
# residual: Gaia - WCS (arcsec; east, north)
dx = (G.ra.values[j] - ra) * f * 3600; dy = (G.dec.values[j] - dec) * 3600
# epoch proper-motion correction ignored (pm ~ few mas/yr, << 0.2" pix)
dx, dy = dx[ok], dy[ok]; px, py = sx[ok], sy[ok]
for it in range(3):                        # clip
    m_ = np.ones(len(dx), bool) if it == 0 else keep
    keep = (np.hypot(dx - np.median(dx[m_]), dy - np.median(dy[m_])) < 3 * 1.4826 * np.median(np.hypot(dx[m_] - np.median(dx[m_]), dy[m_] - np.median(dy[m_]))) + 1e-9)
dx, dy, px, py = dx[keep], dy[keep], px[keep], py[keep]
print(f'clipped sample {len(dx)}; mean resid (E,N) {dx.mean():+.3f},{dy.mean():+.3f} arcsec; rms {dx.std():.3f},{dy.std():.3f}')
out['astrom'] = dict(n=int(len(dx)), mean=[float(dx.mean()), float(dy.mean())], rms=[float(dx.std()), float(dy.std())])
# polynomial fit in tangent offsets of the pixel position (E,N arcsec) -- shear is a derivative in sky coordinates
# convert pixel to sky tangent offsets about image centre
ra_c, dec_c = w.wcs_pix2world(xc, yc, 0)
def tang(xp, yp):
    r_, d_ = w.wcs_pix2world(xp, yp, 0)
    a, b = SC.tangent_offsets(r_, d_, float(ra_c), float(dec_c))
    return np.asarray(a) * 206265, np.asarray(b) * 206265      # arcsec? tangent_offsets returns radians
ex_, ey_ = tang(px, py)
sc = 1500.0
def design(a, b, order):
    cols = [(a / sc) ** i * (b / sc) ** k for i in range(order + 1) for k in range(order + 1 - i)]
    dcols = lambda: None
    return np.stack(cols, 1), [(i, k) for i in range(order + 1) for k in range(order + 1 - i)]
res_out = {}
for order in (1, 2, 3, 4):
    A, ik = design(ex_, ey_, order)
    cx = np.linalg.lstsq(A, dx, rcond=None)[0]; cy = np.linalg.lstsq(A, dy, rcond=None)[0]
    rms = np.hypot(dx - A @ cx, dy - A @ cy).std()
    # Jacobian on a grid of galaxy positions
    def jac(a, b, c):
        da = sum(c[n] * i * (a / sc) ** max(i - 1, 0) * (b / sc) ** k / sc for n, (i, k) in enumerate(ik) if i > 0) if True else 0
        db = sum(c[n] * k * (a / sc) ** i * (b / sc) ** max(k - 1, 0) / sc for n, (i, k) in enumerate(ik) if k > 0)
        return da, db
    gxa, gya = tang(gx_[::20], gy_[::20])
    dxa, dxb = jac(gxa, gya, cx); dya, dyb = jac(gxa, gya, cy)        # d(dx)/dE, d(dx)/dN, d(dy)/dE, d(dy)/dN  (dimensionless)
    g1 = 0.5 * (dxa - dyb); g2 = 0.5 * (dxb + dya)
    phi_ = np.arctan2(gya, gxa)
    # tangential component: -(g1 cos2phi + g2 sin2phi); bias to our g_t is of opposite sign
    gt_ = -(g1 * np.cos(2 * phi_) + g2 * np.sin(2 * phi_))
    Rm = np.hypot(gxa, gya) / 206265 * Dl
    mg, _, ng = binned(Rm, gt_)
    print(f'poly order {order}: resid rms {rms:.3f}" ; distortion shear gamma_t(R) (Gaia-WCS) {fmt(mg, 4)}   [bias on our g_t = minus this]')
    res_out[order] = dict(rms=float(rms), gt=mg.tolist())
out['distortion_gt'] = res_out
# radial-only residual profile
Xp, Yp = rbin(px, py); Rp = np.hypot(Xp, Yp)
ph = np.arctan2(Yp, Xp)
dr = dx * 0
# decompose residual in sky frame about centre
dr = dx * np.cos(np.arctan2(ey_, ex_)) + dy * np.sin(np.arctan2(ey_, ex_))
dtan = -dx * np.sin(np.arctan2(ey_, ex_)) + dy * np.cos(np.arctan2(ey_, ex_))
Re = np.hypot(ex_, ey_) / 206265 * Dl
eds = np.linspace(0, 1.0, 1) if False else np.array([0, .4, .8, 1.2, 1.6, 2.0, 2.6, 3.2])
mr, er_, nr = binned(Re, dr, eds); mtn, _, _ = binned(Re, dtan, eds)
print('radial resid (arcsec) by R', eds.tolist(), fmt(mr), '| N', nr.tolist()); print('tangential resid', fmt(mtn))
out['radial_resid'] = dict(edges=eds.tolist(), dr=mr.tolist(), dt=mtn.tolist())
json.dump(out, open(config.SHAPES_OUT / f'{name}_fieldpattern.json', 'w'), indent=1, default=float)
