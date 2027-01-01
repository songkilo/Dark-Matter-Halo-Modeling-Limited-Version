"""A209 flat-g_t diagnosis: python scripts/shapes/diagnose_gt.py A209 [tag]   -> prints summaries, writes outputs/shapes/<cl>_diag.json
Tests: random points, position-angle, PSF tangential, S/N-size-mag splits, centre, boost, strict z cuts."""
import json, sys, glob
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
import config, shear_cat as SC
from astropy.io import fits
from scipy.spatial import cKDTree
from shapes import clusters
from shapes.analyze_cluster import load_photoz

name = sys.argv[1] if len(sys.argv) > 1 else 'A209'
shp = sys.argv[2] if len(sys.argv) > 2 else name       # shapes file stem
cl = clusters.CLUSTERS[name]; z_l, ra0, dec0 = cl['z'], cl['ra'], cl['dec']
Dl = SC.d_ang(z_l)
tab = fits.getdata(config.SHAPES_OUT / f'{shp}_shapes.fits', memmap=False)
tab = {k: np.asarray(tab[k]).astype(tab[k].dtype.newbyteorder('=')) for k in tab.dtype.names}
use = tab['flags'] == 0
pz = load_photoz(cl['photoz'])
f = np.cos(np.radians(dec0))
d, j = cKDTree(np.c_[pz['ra'] * f, pz['dec']]).query(np.c_[tab['ra'] * f, tab['dec']])
mt = d * 3600 < 1.0
zb = np.where(mt, pz['zb'][j], np.nan); od = np.where(mt, pz['odds'][j], 0.0); rcm = np.where(mt, pz['rc'][j], np.nan)
tab['z_phot'] = zb
N = len(use)
print(f'{name}: {use.sum()} usable, {(use&mt).sum()} matched')
EDGES = np.geomspace(0.3, 2.6, 9)


def xy(ra, dec, r0, d0):
    x, y = SC.tangent_offsets(ra, dec, r0, d0)
    return x * Dl, y * Dl


def prof(e1, e2, w, sens, sig, X, Y, edges=EDGES):
    """tangential/cross shear profile of galaxies at offsets X,Y (Mpc) from a centre."""
    R = np.hypot(X, Y); phi = np.arctan2(Y, X)
    c, s = np.cos(2 * phi), np.sin(2 * phi)
    et = -(e1 * c + e2 * s); ex = e1 * s - e2 * c
    nb = len(edges) - 1
    bi = np.searchsorted(edges, R, side='right') - 1
    ok = (bi >= 0) & (bi < nb)
    bi = bi[ok]
    S = lambda a: np.bincount(bi, a[ok], minlength=nb)
    den = S(w * sens)
    g = S(w * et) / np.maximum(den, 1e-12); gx = S(w * ex) / np.maximum(den, 1e-12)
    err = np.sqrt(S(w ** 2 * sig ** 2)) / np.maximum(den, 1e-12)
    return g, gx, err, np.bincount(bi, minlength=nb)


def arr(mask):
    return {k: tab[k][mask] for k in ('ra', 'dec', 'e1', 'e2', 'weight', 'sens', 'sigma_e', 'mag', 'snr', 'size_ratio', 'x', 'y')}


def run(mask, centre=(ra0, dec0), edges=EDGES, label=''):
    a = arr(mask)
    X, Y = xy(a['ra'], a['dec'], *centre)
    return prof(a['e1'], a['e2'], a['weight'], a['sens'], a['sigma_e'], X, Y, edges)


def show(label, g, gx, err, n, extra=''):
    A = np.sum(g / err ** 2 / EDGES[:-1].size * 0 + 0)
    print(f'{label:34s} g_t=' + ' '.join(f'{v:+.3f}' for v in g) + f' | chi2_x={np.sum((gx/err)**2):.1f} {extra}')


out = {}
base = use & mt & (od >= 0.8) & (zb > z_l + 0.15)
g, gx, err, n = run(base)
show('baseline', g, gx, err, n); print('  err   ', ' '.join(f'{v:.3f}' for v in err), ' N', n.tolist())
out['baseline'] = dict(g=g.tolist(), err=err.tolist(), n=n.tolist())

# ---- 1. random points: centres uniform in the image, sources with R_cluster>1.0 Mpc only (cluster excluded)
a = arr(base)
XC, YC = xy(a['ra'], a['dec'], ra0, dec0)
Rcl = np.hypot(XC, YC)
rng = np.random.default_rng(1)
ra_lo, ra_hi, de_lo, de_hi = a['ra'].min(), a['ra'].max(), a['dec'].min(), a['dec'].max()
cen = []
while len(cen) < 400:
    r, dd = rng.uniform(ra_lo, ra_hi), rng.uniform(de_lo, de_hi)
    xr, yr = xy(np.array([r]), np.array([dd]), ra0, dec0)
    if np.hypot(xr[0], yr[0]) > 1.5 and (a['ra'] > 0).any():
        cen.append((r, dd))
sel_out = Rcl > 1.0
redges = np.geomspace(0.3, 1.5, 6)
G = []; Gx = []; E = []
for c in cen:
    X, Y = xy(a['ra'][sel_out], a['dec'][sel_out], *c)
    g, gx, err, n = prof(a['e1'][sel_out], a['e2'][sel_out], a['weight'][sel_out], a['sens'][sel_out], a['sigma_e'][sel_out], X, Y, redges)
    G.append(g); Gx.append(gx); E.append(err)
G = np.array(G); E = np.array(E); Gx = np.array(Gx)
ok = np.isfinite(G) & (E < 0.2)
w = np.where(ok, 1 / E ** 2, 0)
gm = (np.where(ok, G, 0) * w).sum(0) / w.sum(0)
# overlap-aware error: bootstrap over centres
bs = []
for _ in range(300):
    ii = rng.integers(0, len(G), len(G))
    bs.append((np.where(ok, G, 0)[ii] * w[ii]).sum(0) / w[ii].sum(0))
gmerr = np.std(bs, 0)
gxm = (np.where(ok, Gx, 0) * w).sum(0) / w.sum(0)
print('RANDOM-POINT stack (R_cl>1Mpc sources) bins', np.round(redges, 2).tolist())
print('  g_t ', ' '.join(f'{v:+.4f}' for v in gm), '\n  err ', ' '.join(f'{v:.4f}' for v in gmerr), '\n  g_x ', ' '.join(f'{v:+.4f}' for v in gxm))
out['random'] = dict(edges=redges.tolist(), g=gm.tolist(), err=gmerr.tolist(), gx=gxm.tolist())

# ---- 1b. mean e1,e2 in the field (additive) and vs position
print('mean e1,e2 base sample:', np.round(np.average(a['e1'], weights=a['weight']), 4), np.round(np.average(a['e2'], weights=a['weight']), 4),
      '+/-', np.round(np.sqrt(np.sum(a['weight'] ** 2 * a['sigma_e'] ** 2)) / a['weight'].sum(), 4))
out['mean_e'] = [float(np.average(a['e1'], weights=a['weight'])), float(np.average(a['e2'], weights=a['weight']))]

# ---- 1c. stars: tangential component of e_star around cluster centre and around random points; and mean
st = [np.load(fn) for fn in sorted(glob.glob(str(config.SHAPES_WORK / name / 'stars_*.npz')))]
st = [s for s in st if int(s['n']) > 0]
sx = np.concatenate([s['x'] for s in st]); sy = np.concatenate([s['y'] for s in st])
ref = st[0]['e'].shape[1] // 2
se = np.concatenate([s['e'][:, ref, :] for s in st])
from astropy.wcs import WCS
wcs = WCS(fits.getheader(cl['image']))
sra, sde = wcs.all_world2pix(sx, sy, 0) if False else wcs.all_pix2world(sx, sy, 0)
print(f'stars: {len(sx)}, mean e*=({se[:,0].mean():+.4f},{se[:,1].mean():+.4f}), rms {np.sqrt((se**2).sum(1).mean()):.3f}')
X, Y = xy(sra, sde, ra0, dec0)
sig1 = np.full(len(X), np.std(se))
sedges = np.geomspace(0.3, 3.0, 7)
gs, gsx, es, ns = prof(se[:, 0], se[:, 1], np.ones(len(X)), np.ones(len(X)), sig1, X, Y, sedges)
print('STAR e_t around cluster centre (bins', np.round(sedges, 2).tolist(), ')\n  e*_t', ' '.join(f'{v:+.4f}' for v in gs), '\n  err ', ' '.join(f'{v:.4f}' for v in es), ' N', ns.tolist())
out['star_et'] = dict(edges=sedges.tolist(), et=gs.tolist(), err=es.tolist(), n=ns.tolist())
# PSF model prediction at galaxies is e*-equivalent; p* tangential at base galaxies (the correction that was subtracted)
Xg, Yg = xy(a['ra'], a['dec'], ra0, dec0)
pt = {}
m = base
p1, p2 = tab['pstar1'][m], tab['pstar2'][m]
gp, _, ep, _ = prof(p1, p2, a['weight'], np.ones(m.sum()), a['sigma_e'], Xg, Yg)
print('p* (PSF anisotropy correction field) tangential at galaxies (unnormalised):', ' '.join(f'{v:+.4f}' for v in gp))
e1o, e2o = tab['e1_obs'][m], tab['e2_obs'][m]
go, gox, eo, _ = prof(e1o, e2o, a['weight'], a['sens'], a['sigma_e'], Xg, Yg)
print('raw e_obs tangential (no PSF correction):', ' '.join(f'{v:+.4f}' for v in go))
out['pstar_t'] = gp.tolist(); out['eobs_t'] = go.tolist()

# ---- 2. position-angle quadrants
X, Y = xy(a['ra'], a['dec'], ra0, dec0)
phi = np.degrees(np.arctan2(Y, X)) % 360
print('QUADRANT (phi from east, ccw) g_t by bin:')
quad = {}
for q in range(4):
    mq = (phi >= 90 * q) & (phi < 90 * (q + 1))
    g, gx, err, n = prof(a['e1'][mq], a['e2'][mq], a['weight'][mq], a['sens'][mq], a['sigma_e'][mq], X[mq], Y[mq])
    show(f'  q{q} [{90*q},{90*(q+1)})', g, gx, err, n); quad[q] = g.tolist()
out['quad'] = quad
# bin-wise coverage by quadrant
print('  coverage N by quadrant, outer 3 bins:', [int(((phi >= 90*q) & (phi < 90*(q+1)) & (np.hypot(X, Y) > EDGES[5])).sum()) for q in range(4)])

# ---- 3. centre at image centre / shifted
h = fits.getheader(cl['image']); ic = wcs.all_pix2world([[h['NAXIS1'] / 2, h['NAXIS2'] / 2]], 0)[0]
print('image centre', np.round(ic, 4), ' cluster', ra0, dec0, ' offset Mpc', np.round(np.hypot(*xy(np.array([ic[0]]), np.array([ic[1]]), ra0, dec0)), 3))
g, gx, err, n = run(base, centre=tuple(ic)); show('centre = image centre', g, gx, err, n); out['img_centre'] = g.tolist()
for lab, c in (('BCG 22.9689,-13.6112', (22.9689, -13.6112)), ('shift +1 arcmin E', (ra0 + 1 / 60 / f, dec0)), ('shift +1 arcmin N', (ra0, dec0 + 1 / 60))):
    g, gx, err, n = run(base, centre=c); show(lab, g, gx, err, n); out['centre_' + lab] = g.tolist()

# ---- 4. splits
def splits():
    for lab, m in (('snr<20', base & (tab['snr'] < 20)), ('snr>=20', base & (tab['snr'] >= 20)),
                   ('size_ratio<1.4', base & (tab['size_ratio'] < 1.4)), ('size_ratio>=1.4', base & (tab['size_ratio'] >= 1.4)),
                   ('mag<23.8', base & (tab['mag'] < 23.8)), ('mag>=23.8', base & (tab['mag'] >= 23.8)),
                   ('x<half', base & (tab['x'] < np.median(tab['x'][base]))), ('x>=half', base & (tab['x'] >= np.median(tab['x'][base]))),
                   ('y<half', base & (tab['y'] < np.median(tab['y'][base]))), ('y>=half', base & (tab['y'] >= np.median(tab['y'][base])))):
        g, gx, err, n = run(m); show(lab, g, gx, err, n); out['split_' + lab] = dict(g=g.tolist(), err=err.tolist())
print('SPLITS'); splits()

# ---- 5. photo-z cuts / all galaxies
print('SELECTIONS')
for lab, m in (('all usable (no z)', use), ('matched, any z', use & mt), ('zb>zl+0.3, odds>=0.9', use & mt & (od >= 0.9) & (zb > z_l + 0.3)),
               ('zb>zl+0.5', use & mt & (od >= 0.8) & (zb > z_l + 0.5)), ('zb>zl+0.15, odds>=0.5', use & mt & (od >= 0.5) & (zb > z_l + 0.15)),
               ('foreground zb<zl-0.05 (null)', use & mt & (od >= 0.8) & (zb < z_l - 0.05)),
               ('cluster-z |dz|<0.05 (members)', use & mt & (np.abs(zb - z_l) < 0.05))):
    g, gx, err, n = run(m); show(lab, g, gx, err, n, f'N={n.sum()}'); out['sel_' + lab] = dict(g=g.tolist(), err=err.tolist(), n=n.tolist())

# ---- 6. density vs R (boost): galaxies/area, in annuli; with good-area correction via random-point image footprint
from shapes.analyze_cluster import good_area_fraction
print('DENSITY n(<R annulus) per arcmin2 (area corrected):')
for lab, m in (('all usable', use), ('bg selection', base), ('z in cluster +-0.05', use & mt & (np.abs(zb - z_l) < 0.05)), ('bright rc<22 matched', use & mt & (rcm < 22))):
    Xs, Ys = xy(tab['ra'][m], tab['dec'][m], ra0, dec0); R = np.hypot(Xs, Ys)
    dens = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        fr, area = good_area_fraction(name, ra0, dec0, lo, hi, Dl)
        dens.append(((R >= lo) & (R < hi)).sum() / (area * fr))
    print(f'  {lab:24s}', ' '.join(f'{v:6.2f}' for v in dens)); out['dens_' + lab] = dens
json.dump(out, open(config.SHAPES_OUT / f'{shp}_diag.json', 'w'), indent=1)
