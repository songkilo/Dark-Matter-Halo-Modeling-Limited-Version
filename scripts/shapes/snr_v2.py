"""Looser shape cuts (S/N, size) with the same image-sim calibration, applied identically to every own-shape cluster.  Nothing existing is overwritten.
   python scripts/shapes/snr_v2.py grid            -> outputs/shapes/snr_v2_grid.json (+ grid shape files in scratch)   [Abell0773 (LS route), A370 (HSC route)]
   python scripts/shapes/snr_v2.py roll S N Z      -> <stem>_shapes_v2.fits, <cl>_gt_v2.json for all own clusters + 3 HSC-route clusters (cut S/N>=S, size>=Z)
Why a post-hoc cut works: pipeline.snr_min=10 and size_min=1.15 only flag; objects with S/N<20 are measured, the S/N>=20 cut is the merge-step HSC-residual cut.
m(S/N,size): the cached image sims (calib_sims, 8 renderings/field) are re-matched ignoring LOWSNR, table extended with a [7,10) bin (other bins unchanged);
validation = independent cached fields (1001-1016) and strong-PSF fields (3001-) for alpha.  m_res (constant, HSC-anchored, A1689) taken at the same S/N cut.
Size < 1.15 r_PSF is not measured by the pipeline (SMALL, no shape) -> size grid limited to 1.2 / 1.15."""
import sys, json, glob, argparse
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts')); sys.path.insert(0, str(ROOT / 'scripts' / 'raw'))
import config, shear_cat as SC
from astropy.io import fits
from astropy.table import Table
from scipy.spatial import cKDTree
from shapes import wl_final as WF, wl_v2 as V2, calib, pipeline as pl, clusters
OUT = config.SHAPES_OUT; LOW = pl.LOWSNR; SE = np.array([7, 10, 14, 20, 30, 50, 100, 1e5])
SCR = Path(config.SHAPES_WORK) / 'snr_v2_grid'; SCR.mkdir(parents=True, exist_ok=True)
F = lambda n: __import__('re').sub(r'[^A-Za-z0-9+.\-_]', '_', n)
OWN = {c: s for c, s in WF.OWN_MAP.items()}                                      # coverage name -> shapes stem (15 own clusters)
HSC = {'Abell 370': 'A370', 'ACT-CL J0022.2-0036': 'ACTJ0022', 'ACT_CL_J0215.4_0030': 'ACTJ0215'}


def apply_rcut(cname):
    from shapes import rcut
    if cname in config.R_INNER_MIN:
        f = OUT / f'{WF.FNAME(cname)}_gt_v2.json'; rcut.apply(f, config.R_INNER_MIN[cname])


def mres(s0):   # A1689 HSC-anchored constant residual (ratio-1) for galaxies with S/N>=s0 (hsc_empirical 'cuts', size>=1.15); S/N 7: not measurable on A1689 (base S/N>=10) -> the S/N>=10 value
    c = [r for r in json.load(open(OUT / 'A1689_hsc_empirical.json'))['cuts'] if r['size_min'] == 1.15 and r['snr_min'] == max(s0, 10)][0]; return c['ratio'] - 1, c['err']


# ------------------------------------------------------------------ simulations
def sims(cal):   # cal = dir name of the calibration sims (own stem; A1689_HSC_r0c1 for the HSC route)
    j = json.load(open(config.SHAPES_CALIB / f'calib_{cal}.json')); pp = pl.Params(**j['params']); cache = Path(config.SHAPES_WORK) / cal / 'calib_sims'
    ld = lambda d, seeds: [list(np.load(f, allow_pickle=True)['res']) for f in (d / f'field_{s}_g0.05.npz' for s in seeds) if f.exists()]
    tr, va = ld(cache, range(1, 25)), ld(cache, range(1001, 1017)); st = ld(cache / 'psf_strong', range(3001, 3009))
    T = calib.assemble(tr, 0.05, pp, ign=LOW); tab = calib.table(T, snr_edges=SE)
    json.dump(dict(cluster=cal, table=tab, note='snr_v2: [7,10) bin added; bins >=10 as calib_<cl>.json'), open(config.SHAPES_CALIB / f'calib_{cal}_v2.json', 'w'))
    return tab, calib.assemble(va, 0.05, pp, ign=LOW), calib.assemble(st, 0.05, pp, ign=LOW), len(tr), len(va)


def sub(T, s0, z0):
    mk = (T['snr'] >= s0) & (T['size'] >= z0); return {k: v[mk] for k, v in T.items()}


def sim_metrics(tab, Tv, Ts, s0, z0):
    s = calib.summarize(sub(Tv, s0, z0), tab); a = calib.leakage(sub(Ts, s0, z0), tab)['alpha']
    return dict(m=s['m'][0], m_err=s['m'][1], c1=s['c1'], c2=s['c2'], alpha=list(a), n=s['n_obj'])


# ------------------------------------------------------------------ shapes file with the new cut
def make_shapes(path_in, tab, s0, z0, mr, path_out):
    h = fits.open(path_in); d = h[1].data; snr = np.nan_to_num(d['snr']); sz = np.nan_to_num(d['size_ratio'], nan=1.0)
    mc = calib.lookup(tab, snr, sz); d['m_cal'] = mc; d['m_res'] = mr; d['sens'] = (1 + mc) * (1 + mr)
    d['flags'] = (d['flags'] & ~LOW) | (LOW * ((snr < s0) | (sz < z0))).astype(np.int32)
    h[1].header['SNRMIN'] = s0; h[1].header['SIZEMIN'] = z0; h[1].header['MRES'] = mr; h.writeto(path_out, overwrite=True); h.close()


def gx_ok(r): return abs(r['chi2x_per_dof'] - 1) < 2 * np.sqrt(2 / max(r['dof_cross'], 1))
def amp(r): return V2.tmpl(r)
def zdiff(ra, ro): (a, sa), (b, sb) = amp(ra), amp(ro); return float((a - b) / np.hypot(sa, sb))
def null_chi(r): g, e = np.array(r['g_t']), np.array(r['err']); ok = np.isfinite(g) & np.isfinite(e) & (e > 0); c, n = float(np.sum((g[ok] / e[ok]) ** 2)), int(ok.sum()); return c, n, bool(c < n + 2 * np.sqrt(2 * n))
def alpha_ok(al): return all(abs(a) < 2 * s for a, s in al if np.isfinite(a))
def alpha_cons(al, ao): return all(abs(a - b) < 2 * max(s, t) for (a, s), (b, t) in zip(al, ao))   # new sample alpha consistent with reference-sample alpha (baseline alpha can be non-zero already)


def alpha_reg(d, sel):
    w = d['weight'][sel]; a = []
    for e, p in ((d['e1'][sel], d['pstar1'][sel]), (d['e2'][sel], d['pstar2'][sel])):
        ok = np.isfinite(e) & np.isfinite(p) & (w > 0); den = np.sum(w[ok] * p[ok] ** 2); a.append((float(np.sum(w[ok] * e[ok] * p[ok]) / den), float(1 / np.sqrt(den))))
    return a


# ------------------------------------------------------------------ LS route (WF.load_own)
def ls_eval(cname, stem, shp_dir, suf, full=True):
    zl = clusters.CLUSTERS[stem]['z']
    WF.SHAPES_DIR, WF.SUF = Path(shp_dir), suf; new = WF.load_own(stem, zl, False); r = WF.measure(new, zl)
    WF.SHAPES_DIR, WF.SUF = OUT, ''; old = WF.load_own(stem, zl, False); out = dict(n_src=r['n_src'], snr_quad=r['snr_quad'], chi2x=f"{r['chi2_cross']:.1f}/{r['dof_cross']}", gx_ok=gx_ok(r), alpha=new['alpha'], alpha_old=old['alpha'], alpha_abs_ok=alpha_ok(new['alpha']), alpha_ok=alpha_cons(new['alpha'], old['alpha']))
    if not full: return out, r
    ro = WF.measure(old, zl); ra = WF.measure(dict(new, sel=new['sel'] & ~old['sel']), zl) if (new['sel'] & ~old['sel']).any() else None
    out.update(n_old=ro['n_src'], snr_old=ro['snr_quad'], n_add=ra['n_src'] if ra else 0, z_added_vs_old=zdiff(ra, ro) if ra else 0.0, added_ok=bool(ra is None or abs(zdiff(ra, ro)) < 1))
    if not (config.DATA_DIR / 'photoz_ls' / f'{stem}.fits').exists(): out.update(null_ok=True, null_chi2='n/a (CLASH P(z))'); return out, r
    tab = Table.read(config.DATA_DIR / 'photoz_ls' / f'{stem}.fits'); tab = tab[(tab['type'] != 'PSF') & np.isfinite(tab['z_phot_median'])]
    cl = clusters.CLUSTERS[stem]; fc = np.cos(np.radians(cl['dec'])); s = Table(fits.getdata(Path(shp_dir) / f'{stem}_shapes{suf}.fits', memmap=False))
    dd, j = cKDTree(np.c_[tab['ra'] * fc, tab['dec']]).query(np.c_[s['ra'] * fc, s['dec']]); hi = np.asarray(tab['z_phot_u68'])[j]
    nul = (s['flags'] == 0) & (dd * 3600 < 1) & (hi < zl); n = len(s)
    rn = WF.measure(dict(new, sel=np.asarray(nul), sc=np.ones(n), zs=np.full(n, np.nan)), zl, boost=False); c, k, ok = null_chi(rn)
    out.update(null_n=rn['n_src'], null_chi2=f'{c:.1f}/{k}', null_ok=ok); return out, r


# ------------------------------------------------------------------ HSC route (own template photo-z, >=3 bands incl. i)
def photometry(stem, idx, ra, dec):
    f = (config.DM_EXT / 'raw_imaging') / stem / 'phot_v2.npz'
    if f.exists():
        z = np.load(f)
        if len(z['idx']) == len(idx) and (z['idx'] == idx).all(): return z['flux'], z['err']
    from astropy.wcs import WCS
    from photutils.aperture import CircularAperture, aperture_photometry
    flux = np.full((len(ra), 5), np.nan); err = np.full((len(ra), 5), np.nan)
    for j, b in enumerate('grizy'):
        h = fits.open(f.parent / f'{stem}_{b}_coadd.fits'); img = np.asarray(h[1].data, np.float32); var = np.asarray(h[3].data, np.float32); mk = np.asarray(h[2].data)
        x, y = WCS(h[1].header).all_world2pix(ra, dec, 0); ny, nx = img.shape; ok = (x > 12) & (x < nx - 12) & (y > 12) & (y < ny - 12)
        ap = CircularAperture(np.c_[x[ok], y[ok]], r=1.0 / 0.168); ph = aperture_photometry(img, ap, error=np.sqrt(np.clip(var, 0, None)))
        fl = ph['aperture_sum'].value; er = ph['aperture_sum_err'].value * 1.3
        bad = aperture_photometry(((mk & (1 << 0 | 1 << 1 | 1 << 2 | 1 << 8 | 1 << 9 | 1 << 10 | 1 << 12)) > 0).astype(np.float32), ap)['aperture_sum'].value > 0.5
        fl[bad] = np.nan; flux[ok, j] = fl; err[ok, j] = er; del img, var, mk, h
    np.savez(f, idx=idx, flux=flux, err=err); return flux, err


def hsc_load(stem, path):
    d = fits.getdata(path, memmap=False); return {k: np.asarray(d[k]).astype(d[k].dtype.newbyteorder('=')) for k in d.dtype.names}


def hsc_prep(stem, RC=0.15):   # photometry + P(z) for the loosest sample (S/N>=7, size>=1.15, flags ignoring LOWSNR), cached
    import photoz_min as PZ
    CL = clusters.CLUSTERS[stem + '_HSC']; d = hsc_load(stem, OUT / f'{stem}_HSC_shapes.fits'); x, y = SC.tangent_offsets(d['ra'], d['dec'], CL['ra'], CL['dec'])
    idx = np.where((np.degrees(np.hypot(x, y)) < RC) & ((d['flags'] & ~LOW) == 0) & (np.nan_to_num(d['snr']) >= 7))[0]
    fl, er = photometry(stem, idx, d['ra'][idx], d['dec'][idx]); fnu = fl / 63095734448.0 * 3631e6; efn = er / 63095734448.0 * 3631e6
    bv = np.isfinite(fnu) & np.isfinite(efn) & (efn > 0); gi = bv[:, 2] & (fnu[:, 2] > 0) & (bv.sum(1) >= 3); mi = d['mag'][idx]
    zg, P = PZ.fit(np.where(bv & gi[:, None], fnu, 0.0), np.where(bv & gi[:, None], efn, 1e3), np.where(gi, mi, 25.0))
    sc = (P * SC.sigcrit_inv(CL['z'], zg)).sum(1); pbg = P[:, zg > CL['z'] + 0.1].sum(1); zmed = zg[(np.cumsum(P, 1) > 0.5).argmax(1)]
    return dict(idx=idx, gi=gi, sc=sc, pbg=pbg, zmed=zmed, zl=CL['z'], ra0=CL['ra'], dec0=CL['dec'], RC=RC)


def hsc_src(d, H, pick):   # d: table dict; pick(H)->bool over H['idx']; only rows still flags==0 in d
    n = len(d['ra']); use = np.zeros(n, bool); use[H['idx']] = d['flags'][H['idx']] == 0; m = pick(H) & use[H['idx']]
    sel = np.zeros(n, bool); SCf = np.zeros(n); ZS = np.full(n, np.nan); sel[H['idx'][m]] = True; SCf[H['idx'][m]] = H['sc'][m]; ZS[H['idx'][m]] = H['zmed'][m]
    return dict(ra=d['ra'], dec=d['dec'], e1=d['e1'], e2=d['e2'], sens=d['sens'], c1=np.zeros(n), c2=np.zeros(n), sig=d['sigma_e'], sc=SCf, zs=ZS, sel=sel, ra0=H['ra0'], dec0=H['dec0'], area=('hsc', H['RC']))


def hsc_eval(stem, H, path_new, full=True):
    pick = lambda H: H['gi'] & (H['pbg'] >= 0.8); d = hsc_load(stem, path_new); src = hsc_src(d, H, pick); r = WF.measure(src, H['zl']); al = alpha_reg(d, src['sel'])
    out = dict(n_src=r['n_src'], snr_quad=r['snr_quad'], chi2x=f"{r['chi2_cross']:.1f}/{r['dof_cross']}", gx_ok=gx_ok(r), alpha=al, alpha_abs_ok=alpha_ok(al))
    if not full: return out, r, src, d
    do = hsc_load(stem, OUT / f'{stem}_HSC_shapes.fits'); so = hsc_src(do, H, pick); out.update(alpha_old=alpha_reg(do, so['sel']), alpha_ok=alpha_cons(al, alpha_reg(do, so['sel']))); ro = WF.measure(so, H['zl']); ad = dict(src, sel=src['sel'] & ~so['sel'])
    ra = WF.measure(ad, H['zl']) if ad['sel'].any() else None
    out.update(n_old=ro['n_src'], snr_old=ro['snr_quad'], n_add=ra['n_src'] if ra else 0, z_added_vs_old=zdiff(ra, ro) if ra else 0.0, added_ok=bool(ra is None or abs(zdiff(ra, ro)) < 1))
    nl = hsc_src(d, H, lambda H: H['gi'] & (H['pbg'] < 0.2)); n = len(d['ra']); nl.update(sc=np.where(nl['sel'], 1.0, 0.0), zs=np.full(n, np.nan))
    rn = WF.measure(nl, H['zl'], boost=False); c, k, ok = null_chi(rn); out.update(null_n=rn['n_src'], null_chi2=f'{c:.1f}/{k}', null_ok=ok); return out, r, src, d


# ------------------------------------------------------------------ grid test
def grid(cuts=((20, 1.2), (20, 1.15), (15, 1.2), (15, 1.15), (10, 1.2), (10, 1.15), (7, 1.2), (7, 1.15))):
    res = {}
    for name, stem, cal, cname in (('Abell0773', 'Abell0773', 'Abell0773', 'Abell0773'), ('A370', 'A370', 'A1689_HSC_r0c1', 'Abell 370')):
        tab, Tv, Ts, ntr, nva = sims(cal); res[name] = {}; H = hsc_prep(stem) if stem == 'A370' else None
        for s0, z0 in cuts:
            mr = mres(s0); pin = OUT / (f'{stem}_HSC_shapes.fits' if H else f'{stem}_shapes.fits'); pout = SCR / (f'{stem}_s{s0}_z{z0}_shapes' + ('' if H else '_v2') + '.fits')
            if H: pout = SCR / f'{stem}_HSC_s{s0}_z{z0}.fits'
            make_shapes(pin, tab, s0, z0, mr[0], pout)
            if H: e, *_ = hsc_eval(stem, H, pout)
            else:
                (SCR / 'ls').mkdir(exist_ok=True); import shutil; shutil.copy(pout, SCR / 'ls' / f'{stem}_shapes_v2.fits'); e, _ = ls_eval(cname, stem, SCR / 'ls', '_v2')
            sm = sim_metrics(tab, Tv, Ts, s0, z0); e.update(sim=sm, m_res=list(mr), sim_ok=bool(abs(sm['m']) < 0.02 and sm['m_err'] < 0.01 and alpha_ok([sm['alpha']])), n_fields=[ntr, nva])
            e['pass'] = bool(e['sim_ok'] and e['gx_ok'] and e['alpha_ok'] and e['added_ok'] and e['null_ok'])
            res[name][f'{s0}_{z0}'] = e
            print(name, s0, z0, 'n', e['n_src'], 'S/N', round(e['snr_quad'], 2), 'variant', e['n_old'], round(e['snr_old'], 2), 'm', round(sm['m'], 4), '+-', round(sm['m_err'], 4), 'gx', e['chi2x'], 'alpha', [(round(a, 3), round(s, 3)) for a, s in e['alpha']], 'simalpha', np.round(sm['alpha'], 3), 'zadd', round(e['z_added_vs_old'], 2), 'null', e['null_chi2'], 'PASS' if e['pass'] else 'fail', flush=True)
    json.dump(res, open(OUT / 'snr_v2_grid.json', 'w'), indent=1, default=float); return res


def own_v2(cname, stem, s0, z0, mr):
    WF.OWN_MAP[cname] = stem; tab, Tv, Ts, *_ = sims(stem); make_shapes(OUT / f'{stem}_shapes.fits', tab, s0, z0, mr[0], OUT / f'{stem}_shapes_v2.fits')
    WF.SHAPES_DIR, WF.SUF = OUT, '_v2'; WF.run(cname, None, tag='_gt_v2'); e, _ = ls_eval(cname, stem, OUT, '_v2'); WF.SUF = ''
    print(cname, e['n_old'], e['n_src'], round(e['snr_old'], 2), round(e['snr_quad'], 2), flush=True); return dict(stem=stem, sim=sim_metrics(tab, Tv, Ts, s0, z0), checks=e)


def one(cname, stem, s0=10, z0=1.15):   # new rollout cluster (own route): gt_v2 with the same cut
    mr = mres(s0); v = own_v2(cname, stem, s0, z0, mr); f = OUT / f'{WF.FNAME(cname)}_gt_v2.json'; o = json.load(open(OUT / f'{WF.FNAME(cname)}_gt_final.json'))
    j = json.load(open(f)); j['snr_v2'] = dict(cut=[s0, z0], m_res=list(mr), n_gt_final=o['n_src'], snr_gt_final=o['snr_quad'], **v); json.dump(j, open(f, 'w'), indent=1, default=float); apply_rcut(cname)


def roll(s0=10, z0=1.15):
    import shutil
    mr = mres(int(s0)); R = {}; sm_cache = {}
    for cname, stem in OWN.items(): R[cname] = own_v2(cname, stem, s0, z0, mr)
    tabH, TvH, TsH, *_ = sims('A1689_HSC_r0c1'); cov = Table.read(config.DATA_DIR / 'shear_coverage.csv').to_pandas().set_index('name')
    for cname, stem in HSC.items():
        H = hsc_prep(stem); pout = OUT / f'{stem}_HSC_shapes_v2.fits'; make_shapes(OUT / f'{stem}_HSC_shapes.fits', tabH, s0, z0, mr[0], pout)
        e, r, src, d = hsc_eval(stem, H, pout); n = r['n_src']
        r.update(cluster=cname, z_l=float(cov.z[cname]), route='own HSC PDR3 grizy (own shapes + own photo-z, >=3 bands incl. i; snr_v2 cut)', pz_source='own template photo-z (grizy 2" aper, >=3 bands incl. i)', hard_cut=False, n_usable=n, n_matched=n,
                 n_unmatched_used=0, alpha_psf=e['alpha'], snr_quad_hardcut=r['snr_quad'], info_T_hardcut=r['info_T'], n_src_hardcut=n, n_per_arcmin2_hardcut=r['n_per_arcmin2'], R_range=[WF.RMIN, WF.RMAX])
        json.dump(r, open(OUT / f'{WF.FNAME(cname)}_gt_v2.json', 'w'), indent=1)
        R[cname] = dict(stem=stem + '_HSC', sim=sim_metrics(tabH, TvH, TsH, s0, z0), checks=e); print(cname, e['n_old'], e['n_src'], flush=True)
    for f in OUT.glob('*_gt_final.json'):   # public HSC Y3 / KiDS shapes: selection fixed by the release -> unchanged
        o = f.with_name(f.name.replace('_gt_final', '_gt_v2'))
        if not o.exists(): j = json.load(open(f)); j['snr_v2_note'] = 'public shapes: unchanged copy of gt_final'; json.dump(j, open(o, 'w'), indent=1)
    for c, v in R.items():
        o = json.load(open(OUT / f'{WF.FNAME(c)}_gt_final.json')); v.update(n_gt_final=o['n_src'], snr_gt_final=o['snr_quad']); j = json.load(open(OUT / f'{WF.FNAME(c)}_gt_v2.json')); j['snr_v2'] = dict(cut=[s0, z0], m_res=list(mr), **v); json.dump(j, open(OUT / f'{WF.FNAME(c)}_gt_v2.json', 'w'), indent=1, default=float)
    for c in R: apply_rcut(c)   # config.R_INNER_MIN (no-op for clusters without an entry)
    json.dump(dict(cut=[s0, z0], m_res=list(mr), clusters=R), open(OUT / 'snr_v2_roll.json', 'w'), indent=1, default=float)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('cut', nargs='*'); a = ap.parse_args()
    if a.cmd == 'grid': grid()
    if a.cmd == 'roll': roll(*map(float, a.cut))
    if a.cmd == 'one': one(a.cut[0], a.cut[1])
