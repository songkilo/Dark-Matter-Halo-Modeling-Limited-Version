"""External validation of the KSB+ pipeline against HSC-SSP Y3 shapes on the same sky (Abell 1689):
    python scripts/shapes/hsc_validate.py [--nboot 300]
Needs outputs/shapes/A1689_HSC_r{0,1}c{0,1,2}_shapes.fits (run_cluster.py) -> outputs/shapes/A1689_vs_HSC.json (summaries only).
Tests: (1) galaxy-by-galaxy g_ours vs g_HSC; (2) tangential-shear profiles on the same galaxies, ratio of amplitudes;
(3) null tests: gt around random points and around stars, PSF leakage of our e vs the PSF model."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
import config, shear_cat as SC
from astropy.io import fits
from astropy.wcs import WCS
from scipy.spatial import cKDTree
from shapes import clusters, run_cluster as RC

CL = 'A1689'
TILES = [f'r{r}c{c}' for r in (0, 1) for c in (0, 1, 2)]
Z_L, RA0, DEC0 = 0.1832, 197.87292, -1.34111
RMIN, RMAX, NB = 0.25, 2.5, 6
rng = np.random.default_rng(1)


def tp(ra, dec):
    x, y = SC.tangent_offsets(ra, dec, RA0, DEC0)
    return x, y                      # radians


def load_ours():
    """Concatenate tiles; each galaxy kept only in the Voronoi cell of its own tile centre (tiles overlap by 50%)."""
    cen, parts, wcs_ = [], [], {}
    for t in TILES:
        S = RC.Setup(f'A1689_HSC_{t}')
        ra, dec = S.wcs.all_pix2world(S.nx / 2, S.ny / 2, 0)
        cen.append(tp(np.array([float(ra)]), np.array([float(dec)])))
        wcs_[t] = S
    cen = np.array([[c[0][0], c[1][0]] for c in cen])
    for i, t in enumerate(TILES):
        d = fits.getdata(config.SHAPES_OUT / f'A1689_HSC_{t}_shapes.fits', memmap=False)
        d = {k: np.asarray(d[k]).astype(d[k].dtype.newbyteorder('=')) for k in d.dtype.names}
        x, y = tp(d['ra'], d['dec'])
        dist = (x[:, None] - cen[:, 0]) ** 2 + (y[:, None] - cen[:, 1]) ** 2
        keep = (np.argmin(dist, 1) == i) & (d['flags'] == 0)
        d = {k: v[keep] for k, v in d.items()}
        d['tile'] = np.full(keep.sum(), i)
        parts.append(d)
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, cen


def load_hsc():
    d = fits.getdata(ROOT.parent / 'DM_external' / 'hsc' / 'cutouts' / 'Abell_1689.fits', memmap=False) if False else \
        fits.getdata(config.SHAPES_WORK.parent / 'hsc' / 'cutouts' / 'Abell_1689.fits', memmap=False)
    d = {k: np.asarray(d[k]).astype(d[k].dtype.newbyteorder('=')) for k in d.dtype.names}
    cat = SC.from_table(d, 'hsc', z_l=Z_L)
    R = 1 - d['i_hsmshaperegauss_derived_rms_e'] ** 2
    out = dict(ra=d['i_ra'], dec=d['i_dec'], e1=cat.e1, e2=cat.e2, w=cat.w, sens=cat.sens, c1=cat.c1, c2=cat.c2,
               zphot=d['dnnz_photoz_best'], sig=d['i_hsmshaperegauss_derived_sigma_e'], R=R,
               mag=d['i_apertureflux_10_mag'], res=d['i_hsmshaperegauss_resolution'], sigtot=cat.sigma_e)
    return out


def gt_stack(x, y, e1, e2, w, ox, oy, edges_rad):
    """Weighted mean tangential/cross ellipticity (e/sens already applied) of sources (x,y) around centres (ox,oy) in radial bins
    (radians).  Returns per-bin sums so bootstrap can resample centres or sources."""
    nb = len(edges_rad) - 1
    St, Sx, Sw = np.zeros(nb), np.zeros(nb), np.zeros(nb)
    tree = cKDTree(np.c_[x, y])
    for cx, cy in zip(ox, oy):
        idx = tree.query_ball_point([cx, cy], edges_rad[-1])
        if not idx:
            continue
        idx = np.array(idx)
        dx, dy = x[idx] - cx, y[idx] - cy
        r = np.hypot(dx, dy)
        b = np.searchsorted(edges_rad, r, side='right') - 1
        ok = (b >= 0) & (b < nb)
        phi = np.arctan2(dy, dx)
        et = -(e1[idx] * np.cos(2 * phi) + e2[idx] * np.sin(2 * phi))
        ex = e1[idx] * np.sin(2 * phi) - e2[idx] * np.cos(2 * phi)
        ww = w[idx]
        St += np.bincount(b[ok], (ww * et)[ok], nb); Sx += np.bincount(b[ok], (ww * ex)[ok], nb); Sw += np.bincount(b[ok], ww[ok], nb)
    return St, Sx, Sw


def wls(x, y, w):
    """y = a x + c weighted; returns a, c."""
    W = w.sum(); mx, my = (w * x).sum() / W, (w * y).sum() / W
    a = (w * (x - mx) * (y - my)).sum() / (w * (x - mx) ** 2).sum()
    return a, my - a * mx


def pair_fit(go, gh, w, sig_h2=None):
    """g_o = (1+m) g_h + c per component stacked (components share the slope).  Also noise-corrected slope
    cov(go,gh)/(var(gh) - <sig_h^2>) (corrects the attenuation by HSC measurement noise)."""
    x = np.concatenate([gh[0], gh[1]]); y = np.concatenate([go[0], go[1]]); ww = np.concatenate([w, w])
    a, c = wls(x, y, ww)
    out = dict(slope=a, c=c)
    if sig_h2 is not None:
        W = ww.sum(); mx, my = (ww * x).sum() / W, (ww * y).sum() / W
        cov = (ww * (x - mx) * (y - my)).sum() / W
        var = (ww * (x - mx) ** 2).sum() / W - (ww * np.concatenate([sig_h2, sig_h2])).sum() / W
        out['slope_nc'] = cov / var
    out['c1'] = wls(gh[0], go[0], w)[1]; out['c2'] = wls(gh[1], go[1], w)[1]
    return out


def boot(fn, n, nb):
    res = [fn(rng.integers(0, n, n)) for _ in range(nb)]
    keys = res[0].keys()
    return {k: float(np.std([r[k] for r in res])) for k in keys}


def main(nboot=200):
    t0 = time.time()
    O, cen = load_ours()
    H = load_hsc()
    fx = np.cos(np.radians(DEC0))
    # ---- match to HSC Y3 (<=0.5")
    ho = cKDTree(np.c_[H['ra'] * fx, H['dec']])
    d, j = ho.query(np.c_[O['ra'] * fx, O['dec']])
    mt = d * 3600 <= 0.5
    # unique HSC objects
    order = np.argsort(d); seen = set(); keep = np.zeros(len(d), bool)
    for i in order:
        if mt[i] and j[i] not in seen:
            seen.add(j[i]); keep[i] = True
    mi, mj = np.where(keep)[0], j[keep]
    res = dict(n_ours=int(len(O['ra'])), n_hsc=int(len(H['ra'])), n_matched=int(len(mi)))
    # footprint of ours: HSC galaxies falling inside our images' Voronoi-cell footprint (approx: within 0.04 deg of any ours galaxy)
    ko = cKDTree(np.c_[O['ra'] * fx, O['dec']])
    dfoot, _ = ko.query(np.c_[H['ra'] * fx, H['dec']])
    foot = dfoot < 0.01
    res['n_hsc_in_footprint'] = int(foot.sum())
    res['match_fraction_of_hsc_in_footprint'] = float(len(mi) / foot.sum())
    # ---- per-galaxy shear estimates
    go = np.array([O['e1'][mi] / O['sens'][mi], O['e2'][mi] / O['sens'][mi]])
    sensH = H['sens'][mj]
    gh = np.array([(H['e1'][mj] - H['c1'][mj]) / sensH, (H['e2'][mj] - H['c2'][mj]) / sensH])
    sigh2 = (H['sig'][mj] / (2 * H['R'][mj])) ** 2          # per-component measurement variance of HSC g
    wgt = 1 / (0.26 ** 2 + sigh2 + np.array(O['sigma_g'][mi]) ** 2)   # common weights (intrinsic + both measurement errors)
    res['pairs_all'] = {k: float(v) for k, v in pair_fit(go, gh, wgt, sigh2).items()}
    res['pairs_all_err'] = boot(lambda ix: pair_fit(go[:, ix], gh[:, ix], wgt[ix], sigh2[ix]), len(mi), nboot)
    ssel = np.abs(go).max(0) < 1.5
    qs = dict(snr=O['snr'][mi], size_ratio=O['size_ratio'][mi], mag_hsc=H['mag'][mj], mag_ours=O['mag'][mi])
    res['trend'] = {}
    for name, q in qs.items():
        edges = np.nanpercentile(q, np.linspace(0, 100, 6)); edges[-1] += 1e-6
        rows = []
        for a, b in zip(edges[:-1], edges[1:]):
            s = (q >= a) & (q < b) & ssel
            if s.sum() < 100: continue
            f = lambda ix, s=s: pair_fit(go[:, s][:, ix], gh[:, s][:, ix], wgt[s][ix], sigh2[s][ix])
            v, e = f(np.arange(s.sum())), boot(f, int(s.sum()), nboot // 2)
            rows.append(dict(lo=float(a), hi=float(b), n=int(s.sum()), m_rel_ols=v['slope'] - 1, err_ols=e['slope'], m_rel_nc=v['slope_nc'] - 1,
                             err_nc=e['slope_nc'], c1=v['c1'], c2=v['c2'], err_c=e['c']))
        res['trend'][name] = rows
    # ---- ensemble tangential-shear profiles
    edges = np.geomspace(RMIN, RMAX, NB + 1) / SC.d_ang(Z_L)           # radians
    zs = H['zphot'][mj]
    bg = zs > Z_L + 0.1
    X, Y = tp(O['ra'][mi], O['dec'][mi])
    ox, oy = np.array([0.0]), np.array([0.0])
    # common-weight, same galaxies: ours (own e/sens) vs HSC (own e/sens)
    sel = bg & ssel
    prof = {}
    def stacks(e1, e2, w, ix):
        return gt_stack(X[ix], Y[ix], e1[ix], e2[ix], w[ix], ox, oy, edges)
    def prof_fn(ix_all, e_o, e_h, w_o, w_h):
        a = stacks(*e_o, w_o, ix_all); b = stacks(*e_h, w_h, ix_all)
        ok = (a[2] > 0) & (b[2] > 0)
        sa, sb = np.where(ok, a[2], 1.0), np.where(ok, b[2], 1.0)
        gt_o, gt_h = np.where(ok, a[0] / sa, 0.0), np.where(ok, b[0] / sb, 0.0)
        A = (gt_o * gt_h * b[2] * ok).sum() / (gt_h ** 2 * b[2] * ok).sum()      # weights ~ HSC sum of weights (noise^-2)
        oo = ok & (np.arange(len(ok)) >= 2)                                         # R > 0.64 Mpc (core blends excluded)
        A_out = (gt_o * gt_h * b[2] * oo).sum() / (gt_h ** 2 * b[2] * oo).sum()
        return dict(A=A, A_out=A_out, xo=(a[1] / sa)[ok].mean(), xh=(b[1] / sb)[ok].mean()), gt_o, gt_h, a[1] / sa, b[1] / sb
    idx = np.where(sel)[0]
    sets = dict(common_weights=(go, gh, wgt, wgt), own_weights=(go, gh, 1 / (0.26 ** 2 + np.array(O['sigma_g'][mi]) ** 2), H['w'][mj]))
    for name, (eo, eh, wo, wh) in sets.items():
        v, gto, gth, gxo, gxh = prof_fn(idx, eo, eh, wo, wh)
        bb = [prof_fn(rng.choice(idx, len(idx)), eo, eh, wo, wh)[0] for _ in range(nboot)]
        bg_all = np.array([[b['A'], b['xo'], b['xh'], b['A_out']] for b in bb])
        # cross-shear chi2 per catalogue by bootstrap covariance-free diagonal
        sg = np.std(bg_all, 0)
        prof[name] = dict(ratio_ours_over_hsc=float(v['A']), err=float(sg[0]), ratio_outer=float(v['A_out']), err_outer=float(sg[3]),
                          cross_shear_mean_ours=float(v['xo']), cross_shear_mean_hsc=float(v['xh']), cross_shear_mean_err_ours=float(sg[1]), n_gal=int(len(idx)),
                          gt_ours=gto.tolist(), gt_hsc=gth.tolist(), gx_ours=gxo.tolist(), gx_hsc=gxh.tolist())
    # per-bin bootstrap errors for the profiles (common weights)
    bb = np.array([[*prof_fn(rng.choice(idx, len(idx)), *sets['common_weights'])[1:3]] for _ in range(nboot)])
    prof['common_weights']['gt_ours_err'] = bb[:, 0].std(0).tolist(); prof['common_weights']['gt_hsc_err'] = bb[:, 1].std(0).tolist()
    # cross-shear nulls
    for name in prof:
        pass
    # S/N-binned amplitude ratio
    snr_edges = np.nanpercentile(O['snr'][mi][sel], [0, 33, 66, 100]); snr_edges[-1] += 1e-6
    prof['ratio_vs_snr'] = []
    for a, b in zip(snr_edges[:-1], snr_edges[1:]):
        s2 = idx[(O['snr'][mi][idx] >= a) & (O['snr'][mi][idx] < b)]
        v = prof_fn(s2, *sets['common_weights'])[0]
        e = np.std([prof_fn(rng.choice(s2, len(s2)), *sets['common_weights'])[0]['A'] for _ in range(nboot // 2)])
        prof['ratio_vs_snr'].append(dict(snr_lo=float(a), snr_hi=float(b), n=int(len(s2)), ratio=float(v['A']), err=float(e)))
    # (c) HSC full catalogue in the footprint (all HSC shapes with photo-z background), own weights, vs ours-on-matched
    fsel = foot & (H['zphot'] > Z_L + 0.1) & (np.abs(H['e1']) < 2) & (H['w'] > 0)
    xh, yh = tp(H['ra'], H['dec'])
    ge = ((H['e1'] - H['c1']) / H['sens'], (H['e2'] - H['c2']) / H['sens'])
    a = gt_stack(xh[fsel], yh[fsel], ge[0][fsel], ge[1][fsel], H['w'][fsel], ox, oy, edges)
    prof['hsc_full_footprint'] = dict(gt=(a[0] / a[2]).tolist(), gx=(a[1] / a[2]).tolist(), n_gal=int(fsel.sum()))
    gh_full = np.where(a[2] > 0, a[0] / np.where(a[2] > 0, a[2], 1), 0.0); gh_m = np.array(prof['common_weights']['gt_hsc'])
    okb = (a[2] > 0) & (gh_m != 0)
    prof['hsc_full_over_hsc_matched'] = float((gh_full * gh_m)[okb].sum() / (gh_m[okb] ** 2).sum())
    res['profile'] = prof
    res['profile']['R_edges_Mpc'] = np.geomspace(RMIN, RMAX, NB + 1).tolist()
    # ---- null tests with our full catalogue (flags==0 galaxies in Voronoi cells), ours e/sens
    X0, Y0 = tp(O['ra'], O['dec'])
    eo1, eo2 = O['e1'] / O['sens'], O['e2'] / O['sens']
    wo = O['weight'] / 1.0
    okg = (np.abs(eo1) < 1.5) & (np.abs(eo2) < 1.5)
    arc = np.radians(np.geomspace(20, 300, 7) / 3600)
    nulls = {}
    # random points inside footprint (use ours-galaxy positions jittered): centres drawn from random galaxies' positions + offset
    ncen = 300
    lo, hi = np.array([X0.min(), Y0.min()]), np.array([X0.max(), Y0.max()])
    cand = lo + (hi - lo) * rng.random((20000, 2))
    dd, _ = cKDTree(np.c_[X0, Y0]).query(cand)
    cand = cand[dd < np.radians(15 / 3600)][:ncen]                  # uniform random points that lie on observed sky
    rc = (cand[:, 0], cand[:, 1]); ncen = len(cand)
    def null_test(cx, cy, label):
        ST, SX, SW = gt_stack(X0[okg], Y0[okg], eo1[okg], eo2[okg], wo[okg], cx, cy, arc)
        # bootstrap over centres
        n = len(cx); per = [gt_stack(X0[okg], Y0[okg], eo1[okg], eo2[okg], wo[okg], cx[i:i + 1], cy[i:i + 1], arc) for i in range(n)]
        P = np.array(per)                                  # n,3,nb
        bt = []
        for _ in range(nboot):
            s = P[rng.integers(0, n, n)].sum(0)
            bt.append([s[0] / s[2], s[1] / s[2]])
        bt = np.array(bt)
        gt, gx = ST / SW, SX / SW
        et, ex = bt[:, 0].std(0), bt[:, 1].std(0)
        nulls[label] = dict(theta_arcsec=(np.degrees(arc) * 3600).round(1).tolist(), gt=gt.tolist(), gt_err=et.tolist(), gx=gx.tolist(),
                            gx_err=ex.tolist(), chi2_gt=float(((gt / et) ** 2).sum()), chi2_gx=float(((gx / ex) ** 2).sum()), dof=len(gt), n_centres=int(n))
    null_test(*rc, 'random_points')
    # stars from the per-tile star files (global image pixel coordinates) -> sky; keep those in own Voronoi cell
    sx, sy = [], []
    for i, t in enumerate(TILES):
        S = RC.Setup(f'A1689_HSC_{t}')
        n_t = 0
        for tt in S.tiles:
            z = np.load(S.work / f'stars_{tt["id"]:02d}.npz')
            if int(z['n']) == 0: continue
            m = z['snr'] > 100 if 'snr' in z.files else np.ones(int(z['n']), bool)
            ra, dec = S.wcs.all_pix2world(z['x'][m], z['y'][m], 0)
            x_, y_ = tp(ra, dec)
            d2 = (x_[:, None] - cen[:, 0]) ** 2 + (y_[:, None] - cen[:, 1]) ** 2
            k = np.argmin(d2, 1) == i
            sx.append(x_[k]); sy.append(y_[k])
    sx, sy = np.concatenate(sx), np.concatenate(sy)
    sel_s = rng.choice(len(sx), min(len(sx), 400), replace=False)
    null_test(sx[sel_s], sy[sel_s], 'stars')
    res['nulls'] = nulls
    # PSF leakage of our e into galaxy e: e_gal = alpha * e_psf_model(at galaxy) + const per tile
    al = {}
    for k, (e, p) in dict(e1=(O['e1'], O['pstar1']), e2=(O['e2'], O['pstar2'])).items():
        w = O['weight']; a, c = wls(p[okg], (e / O['sens'])[okg], w[okg])
        f = lambda ix: dict(a=wls(p[okg][ix], (e / O['sens'])[okg][ix], w[okg][ix])[0])
        al[k] = dict(alpha=float(a), err=boot(f, int(okg.sum()), nboot // 2)['a'], c=float(c))
    # leakage of the DIFFERENCE (ours - HSC) into our PSF model: isolates our leakage relative to HSC's
    pm1, pm2 = O['pstar1'][mi], O['pstar2'][mi]
    pp = np.concatenate([pm1, pm2]); dd_ = np.concatenate([go[0] - gh[0], go[1] - gh[1]]); hh_ = np.concatenate([gh[0], gh[1]]); ww = np.concatenate([wgt, wgt])
    for nm, yv in (('ours_minus_hsc', dd_), ('hsc', hh_)):
        a_, c_ = wls(pp, yv, ww)
        bt = [wls(pp[ix], yv[ix], ww[ix])[0] for ix in (rng.integers(0, len(pp), len(pp)) for _ in range(nboot // 2))]
        al[nm] = dict(alpha=float(a_), err=float(np.std(bt)))
    res['psf_leakage_alpha'] = al
    res['seconds'] = time.time() - t0
    json.dump(res, open(config.SHAPES_OUT / 'A1689_vs_HSC.json', 'w'), indent=1)
    # --- summary print
    p = res['pairs_all']; e = res['pairs_all_err']
    print(f"matched {res['n_matched']}/{res['n_ours']} (HSC in footprint {res['n_hsc_in_footprint']})")
    print(f"pairs: m_rel(OLS)={p['slope']-1:+.3f}+-{e['slope']:.3f}  m_rel(noise-corr)={p['slope_nc']-1:+.3f}+-{e['slope_nc']:.3f}  c={p['c']:+.4f}+-{e['c']:.4f} c1={p['c1']:+.4f} c2={p['c2']:+.4f}")
    for k, rows in res['trend'].items():
        print(k, ' | '.join(f"[{r['lo']:.1f},{r['hi']:.1f}] n={r['n']} OLS {r['m_rel_ols']:+.2f}+-{r['err_ols']:.2f} NC {r['m_rel_nc']:+.2f}+-{r['err_nc']:.2f}" for r in rows))
    for k in ('common_weights', 'own_weights'):
        print(f"profile ratio ours/HSC [{k}] = {prof[k]['ratio_ours_over_hsc']:.3f} +- {prof[k]['err']:.3f}  (n={prof[k]['n_gal']})")
    print('ratio vs snr', [(round(r['snr_lo']), round(r['ratio'], 2), round(r['err'], 2)) for r in prof['ratio_vs_snr']])
    print('gt ours', np.round(prof['common_weights']['gt_ours'], 4).tolist()); print('gt hsc ', np.round(prof['common_weights']['gt_hsc'], 4).tolist())
    print('hsc_full/hsc_matched', prof['hsc_full_over_hsc_matched'])
    for k, v in nulls.items():
        print(f"null {k}: chi2_gt={v['chi2_gt']:.1f} chi2_gx={v['chi2_gx']:.1f} /{v['dof']}; gt={np.round(v['gt'],4).tolist()}")
    print('alpha', al)
    print('outer ratio', {k: (round(prof[k]['ratio_outer'], 3), round(prof[k]['err_outer'], 3)) for k in ('common_weights', 'own_weights')})


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--nboot', type=int, default=200)
    main(ap.parse_args().nboot)
