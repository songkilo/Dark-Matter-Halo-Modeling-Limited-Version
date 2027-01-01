"""Source-loss diagnosis + relaxed background selection (v2) for A370 (HSC route, own photo-z) and Abell0773 (LS route).
   python scripts/shapes/wl_v2.py  -> outputs/shapes/wl_v2_<cluster>.json (+ wl_v2_summary.json). Never touches *_gt_final.json; wl_final defaults unchanged.
v2 = (i) photo-z with missing bands allowed (A370: g,r cover only ~46 % of tile; requiring all 5 bands loses area), (ii) P(z>zl+0.1) cut instead of l68>zl / pbg>=0.8,
(iii) sources without photo-z (faint, mag>22) kept with stacked N(z) of photo-z'd sources of the same field in the same mag bin; Sigma_crit^-1 <- P(z)-averaged => dilution
by foreground/members automatically down-weighted; residual cluster-member dilution corrected by the boost factor (n(R)/n(2.2-3 Mpc))."""
import sys, json
from pathlib import Path
import numpy as np
from scipy.stats import norm
from scipy.spatial import cKDTree
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts')); sys.path.insert(0, str(ROOT / 'scripts' / 'raw'))
import config, shear_cat as SC
from astropy.io import fits
from astropy.table import Table
from shapes import wl_final as WF, clusters
OUT = config.SHAPES_OUT


def tmpl(a):   # amplitude of DeltaSigma ~ A/R fit, from measure() output
    R = np.array(a['R_bin']); d = np.array(a['dSigma_t']); e = np.array(a['dSigma_err']); ok = np.isfinite(R) & np.isfinite(d) & np.isfinite(e) & (e > 0)
    w = 1 / (R[ok] * e[ok]) ** 2 * R[ok] ** 0  # A = sum(d/R/e^2)/sum(1/R^2/e^2)
    A = np.sum(d[ok] / R[ok] / e[ok] ** 2) / np.sum(1 / R[ok] ** 2 / e[ok] ** 2); sA = 1 / np.sqrt(np.sum(1 / R[ok] ** 2 / e[ok] ** 2)); return float(A), float(sA)


def summ(r, name):
    A, sA = tmpl(r)
    return dict(variant=name, n_src=r['n_src'], n_per_arcmin2=round(r['n_per_arcmin2'], 2), snr_quad=round(r['snr_quad'], 2), snr_noboost=round(r['snr_noboost'], 2), snr_cov=round(r['snr_with_lss'], 2),
                beta_mean=round(r['beta_mean'], 3), fb=round(r['fb'], 3), chi2x_dof=f"{r['chi2_cross']:.1f}/{r['dof_cross']}", boost=[round(b, 2) for b in r['boost']], boost_applied=[round(b, 2) for b in r['boost_applied']],
                A_dSigma_1overR=[A, sA], mean_zs=r.get('mean_zs'))


def nz_field(med_sc_z, mag, n_min=60, edges=(21.0, 22.0, 23.0, 24.0, 99)):
    """stacked P(z)-averaged sc per mag bin from sources with photo-z (arrays: sc, mag); returns bin edges, mean sc per bin, counts"""
    sc = med_sc_z; k = np.clip(np.searchsorted(edges, mag, side='right') - 1, 0, len(edges) - 2); m = np.array([sc[k == i].mean() if (k == i).sum() else np.nan for i in range(len(edges) - 1)])
    n = np.array([(k == i).sum() for i in range(len(edges) - 1)])
    for i in range(len(m)):
        if n[i] < n_min or not np.isfinite(m[i]):   # fall back to nearest populated brighter bin (conservative: brighter => lower z-tail? brighter bins have lower <sc> -> conservative for beta)
            j = i - 1
            while j >= 0 and (n[j] < n_min or not np.isfinite(m[j])): j -= 1
            m[i] = m[j] if j >= 0 else np.nanmean(m[n >= n_min]) if (n >= n_min).any() else 0
    return np.array(edges), m, n, k


# ------------------------------------------------------------------ A370: own HSC photo-z (reuses cached phot.npz, same circle as pilot_hsc.py)
def a370(stem='A370', cname='Abell 370', RCIRC=0.15):
    import photoz_min as PZ
    CL = clusters.CLUSTERS[stem + '_HSC']; zl, ra0, dec0 = CL['z'], CL['ra'], CL['dec']
    d = fits.getdata(OUT / f'{stem}_HSC_shapes.fits', memmap=False); d = {k: np.asarray(d[k]).astype(d[k].dtype.newbyteorder('=')) for k in d.dtype.names}; n0 = len(d['ra'])
    x, y = SC.tangent_offsets(d['ra'], d['dec'], ra0, dec0); inc = (np.degrees(np.hypot(x, y)) < RCIRC) & (d['flags'] == 0); idx = np.where(inc)[0]
    ph = np.load((config.DM_EXT / 'raw_imaging') / stem / 'phot.npz'); fl, er = ph['flux'], ph['err']
    fnu = fl / 63095734448.0 * 3631e6; efn = er / 63095734448.0 * 3631e6
    bv = np.isfinite(fnu) & np.isfinite(efn) & (efn > 0); nb = bv.sum(1); all5 = bv.all(1); gi = bv[:, 2] & (fnu[:, 2] > 0) & (nb >= 3)
    mi = d['mag'][idx]
    zg, P = PZ.fit(np.where(bv & gi[:, None], fnu, 0.0), np.where(bv & gi[:, None], efn, 1e3), np.where(gi, mi, 25.0))
    sci = SC.sigcrit_inv(zl, zg); sc = (P * sci).sum(1); pbg = P[:, zg > zl + 0.1].sum(1); zmed = zg[(np.cumsum(P, 1) > 0.5).argmax(1)]
    funnel = dict(n_usable_all=int((d['flags'] == 0).sum()), in_circle=int(inc.sum()), i_band_valid=int(bv[:, 2].sum()), per_band_valid=bv.sum(0).tolist(), all5=int(all5.sum()), relaxed_ge3bands_incl_i=int(gi.sum()),
                  pbg_ge_0p8_all5=int((all5 & (pbg >= .8)).sum()), pbg_ge_0p8_relaxed=int((gi & (pbg >= .8)).sum()), pbg_ge_0p5_relaxed=int((gi & (pbg >= .5)).sum()))
    edges, msc, nmag, kk = nz_field(sc[gi], mi[gi])
    def build(sel_phot, add_unm):
        sel = np.zeros(n0, bool); SCf = np.zeros(n0); ZS = np.full(n0, np.nan)
        sel[idx[sel_phot]] = True; SCf[idx[sel_phot]] = sc[sel_phot]; ZS[idx[sel_phot]] = zmed[sel_phot]
        if add_unm:
            um = ~gi & (mi > 22.0) & np.isfinite(mi); kq = np.clip(np.searchsorted(edges, mi[um], side='right') - 1, 0, len(edges) - 2)
            sel[idx[um]] = True; SCf[idx[um]] = msc[kq]; ZS[idx[um]] = np.nan
        return dict(ra=d['ra'], dec=d['dec'], e1=d['e1'], e2=d['e2'], sens=d['sens'], c1=np.zeros(n0), c2=np.zeros(n0), sig=d['sigma_e'], sc=SCf, zs=ZS, sel=sel, ra0=ra0, dec0=dec0, area=('hsc', RCIRC))
    V = {'variant (5 bands, pbg>=0.8)': (all5 & gi & (pbg >= .8), False), 'v1 relaxed bands, pbg>=0.8': (gi & (pbg >= .8), False), 'v2 relaxed bands, pbg>=0.5': (gi & (pbg >= .5), False),
         'v3 = v2 + unmatched mag>22 (field N(z))': (gi & (pbg >= .5), True), 'v4 all P(z)-weighted + unmatched': (gi, True)}
    res = []; full = {}
    for nm, (m, u) in V.items():
        r = WF.measure(build(m, u), zl); res.append(summ(r, nm)); full[nm] = r
    # contamination check: amplitude of DeltaSigma(1/R) of the *added* sources (v3 minus variant) vs variant
    old = build(V['variant (5 bands, pbg>=0.8)'][0], False); new = build(*V['v3 = v2 + unmatched mag>22 (field N(z))'])
    add = dict(new); add['sel'] = new['sel'] & ~old['sel']; ra_ = WF.measure(add, zl); res.append(summ(ra_, 'added-only (v3 minus variant)'))
    # null: foreground-ish sample (pbg<0.2): g_t should be ~0 in DeltaSigma
    fg = gi & (pbg < 0.2); srcf = build(fg, False); srcf['sc'] = np.where(srcf['sel'], np.maximum(srcf['sc'], 1e-3 * np.nanmax(srcf['sc'])), 0); rf = WF.measure(srcf, zl); res.append(summ(rf, 'null: pbg<0.2 foreground/members'))
    return dict(cluster=cname, z_l=zl, funnel=funnel, magbins=edges.tolist(), field_sc_by_mag=msc.tolist(), n_by_mag=nmag.tolist(), variants=res), full


# ------------------------------------------------------------------ LS route (own shapes + LS Gaussian P(z))
def ls_route(cname, stem, rad=1.0):
    from shapes.wl_final import OWN_MAP
    zl = clusters.CLUSTERS[stem]['z']; cl = clusters.CLUSTERS[stem]; ra0, dec0 = cl['ra'], cl['dec']
    tab = fits.getdata(OUT / f'{stem}_shapes.fits', memmap=False); tab = {k: np.asarray(tab[k]).astype(tab[k].dtype.newbyteorder('=')) for k in tab.dtype.names}
    use = tab['flags'] == 0; n = len(tab['ra']); fc = np.cos(np.radians(dec0))
    pz = Table.read(config.DATA_DIR / 'photoz_ls' / f'{stem}.fits'); pzt = pz
    pz = pz[(pz['type'] != 'PSF') & np.isfinite(pz['z_phot_median'])]
    dd, j = cKDTree(np.c_[pz['ra'] * fc, pz['dec']]).query(np.c_[tab['ra'] * fc, tab['dec']]); dd = dd * 3600
    med = np.asarray(pz['z_phot_median'])[j]; lo = np.asarray(pz['z_phot_l68'])[j]; hi = np.asarray(pz['z_phot_u68'])[j]; sig = np.maximum((hi - lo) / 2, 0.02)
    mag = tab['mag']; fin = np.isfinite(med) & np.isfinite(lo) & np.isfinite(sig)
    funnel = dict(n_shapes=n, usable=int(use.sum()), match_frac_by_radius={f'{r}"': float((use & (dd < r)).sum() / use.sum()) for r in (0.5, 1.0, 1.5, 2.0, 3.0)}, LS_depth_mag_r_median_matched=float(np.nanmedian(np.asarray(pz['mag_r'])[j][use & (dd < 1)])),
                  median_mag_unmatched=float(np.nanmedian(mag[use & (dd >= 1)])), median_mag_matched=float(np.nanmedian(mag[use & (dd < 1)])))
    def build(rad_, pbg_min, lo_cut, unm_mag, nzsrc):
        mt = (dd < rad_) & fin; sc = np.zeros(n); zs = np.full(n, np.nan)
        sc[mt] = WF.sc_gauss(zl, med[mt], sig[mt]); zs[mt] = med[mt]
        pb = np.zeros(n); pb[mt] = norm.sf((zl + 0.1 - med[mt]) / sig[mt])
        sel = use & mt & ((lo > zl) if lo_cut else (pb >= pbg_min))
        if unm_mag is not None:
            um = use & ~mt & np.isfinite(mag) & (mag > unm_mag)
            if nzsrc == 'pooled':
                nz = WF.build_nz(); sc[um], kq = WF.sc_from_nz(zl, nz, mag[um])
            else:   # same-field matched sources, mag bins
                ed, m, nn, _ = nz_field(sc[use & mt], mag[use & mt], edges=(21.0, 22.0, 23.0, 24.0, 99)); kq = np.clip(np.searchsorted(ed, mag[um], side='right') - 1, 0, len(ed) - 2); sc[um] = m[kq]
            sel |= um
        return dict(ra=tab['ra'], dec=tab['dec'], e1=tab['e1'], e2=tab['e2'], sens=tab['sens'], c1=np.zeros(n), c2=np.zeros(n), sig=tab['sigma_e'], sc=sc, zs=zs, sel=sel, ra0=ra0, dec0=dec0, area=('own', stem))
    V = {'variant (l68>zl + unm mag>22 pooled N(z))': (1.0, 0, True, 22.0, 'pooled'), 'variant without unmatched': (1.0, 0, True, None, None),
         'v1 pbg>=0.5 + unm pooled': (1.0, .5, False, 22.0, 'pooled'), 'v2 pbg>=0.5 + unm field N(z)': (1.0, .5, False, 22.0, 'field'),
         'v2b pbg>=0.5, match 2"': (2.0, .5, False, 22.0, 'field'), 'v3 pbg>=0.8 + unm field N(z)': (1.0, .8, False, 22.0, 'field'), 'v4 all P(z)-weighted + unm field': (1.0, 0.0, False, 22.0, 'field')}
    res = []; srcs = {}
    for nm, a in V.items():
        srcs[nm] = build(*a); res.append(summ(WF.measure(srcs[nm], zl), nm))
    o = srcs['variant (l68>zl + unm mag>22 pooled N(z))']; nw = srcs['v2 pbg>=0.5 + unm field N(z)']; ad = dict(nw); ad['sel'] = nw['sel'] & ~o['sel']; res.append(summ(WF.measure(ad, zl), 'added-only (v2 minus variant)'))
    return dict(cluster=cname, z_l=zl, funnel=funnel, variants=res)


if __name__ == '__main__':
    out = {}
    out['A370'], _ = a370()
    out['Abell0773'] = ls_route('Abell0773', 'Abell0773')
    for k, v in out.items():
        json.dump(v, open(OUT / f'wl_v2_{k}.json', 'w'), indent=1, default=float)
        print(k, json.dumps(v['funnel']))
        for r in v['variants']: print('  ', r['variant'], 'n', r['n_src'], r['n_per_arcmin2'], 'S/N', r['snr_quad'], 'noboost', r['snr_noboost'], 'cov', r['snr_cov'], 'beta', r['beta_mean'], 'fb', r['fb'], 'chi2x', r['chi2x_dof'], 'A', [f'{a:.3g}' for a in r['A_dSigma_1overR']])
        print('   boost(v-last):', v['variants'][3]['boost'], v['variants'][3]['boost_applied'])
