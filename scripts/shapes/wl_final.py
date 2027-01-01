"""Homogeneous weak-lensing tangential shear for every cluster in data/shear_coverage.csv (one config).
   python scripts/shapes/wl_final.py [cluster ...] [--hard] [--tag X]      (no args: all 55)
Estimator: Sigma_crit-weighted DeltaSigma_t (weights sc/var), sc = <Sigma_crit^-1>_P(z) per source (Gaussian P(z) from LS median/l68/u68,
HSC DNNZ PDF, KiDS SOM n(z) per tomo bin; unmatched own-shape sources: stacked faint-tail N(z)); loose cut z_l68>z_l; boost from n(R)/n(2.2-3 Mpc)
applied where B-1>2 sigma_B; R 0.25-2.2 Mpc, 8 log bins; error = shape noise + Limber LSS covariance. g_t_eff = DeltaSigma * <sc>_w.
Outputs outputs/shapes/<cl>_gt_final.json (+ wl_all_summary.csv/.md via --summary)."""
import argparse, json, sys, re
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
import config, shear_cat as SC
from astropy.io import fits
from astropy.table import Table
from scipy.spatial import cKDTree
from shapes import clusters

OUT = config.SHAPES_OUT
SHAPES_DIR, SUF = OUT, ''     # snr_v2.py overrides to read <stem>_shapes_v2.fits (defaults unchanged)
RMIN, RMAX, NB, RREF = 0.25, 2.2, 8, 3.0
EDGES = np.geomspace(RMIN, RMAX, NB + 1)
ZG = np.arange(0.0, 4.0001, 0.01)
HSC_DIR = config.SHAPES_WORK.parent / 'hsc' / 'cutouts'
KIDS_DIR = config.SHAPES_WORK.parent / 'kids1000' / 'cutouts'
# coverage name -> (route, key). own: shapes stem, LS photo-z file stem (None -> CLASH photo-z)
OWN_MAP = {'A1758': 'A1758', 'A209': 'A209_2010', 'A2218': 'A2218', 'Abell0773': 'Abell0773', 'Abell1602': 'Abell1602', 'abell851': 'abell851',
           'CL0016+1609': 'CL0016+1609', 'Cl0024': 'Cl0024', 'CL1137.5+3000': 'CL1137.5+3000', 'CL1350.0+6007': 'CL1350.0+6007',
           'MACS J0416.1-2403': 'MACS0416', 'MACSJ0454.1-0300': 'MACSJ0454.1-0300', 'MACSJ1621.3+3810': 'MACSJ1621.3+3810',
           'PSZ2 G091.83+26.11': 'PSZ2_G091.83+26.11', 'RX J0826.1+2625': 'RX_J0826.1+2625'}
HSC_MAP = {'Abell 1689': 'Abell_1689', 'CAMIRA_J1610.3_4325': 'CAMIRA_J1610.3_4325', 'Cl 1429+4241': 'Cl_1429+4241', 'Cosmos': 'Cosmos',
           'HSCJ015718_024935': 'HSCJ015718_024935', 'HSCJ015801_024426': 'HSCJ015801_024426', 'HSCJ020019_061754': 'HSCJ020019_061754',
           'HSCJ020517_043920': 'HSCJ020517_043920', 'HSCJ020654_022328': 'HSCJ020654_022328', 'SpARCS_J0224_0034': 'SpARCS_J0224_0034',
           'XLSS_J022303.0_043622': 'XLSS_J022303.0_043622'}
KIDS_MAP = {'Abell2744': 'Abell2744'}
NOUNM = False
FNAME = lambda n: re.sub(r'[^A-Za-z0-9+.\-_]', '_', n).replace(' ', '_')
MAGBINS = [22.0, 23.5, 24.5, 25.5, 99]


def sc_grid(zl):
    return SC.sigcrit_inv(zl, ZG)


def sc_gauss(zl, med, sig):
    """<Sigma_crit^-1>_P(z) for Gaussian P(z) (truncated at z>0), arrays med,sig."""
    s = sc_grid(zl); out = np.empty(len(med))
    for i in range(0, len(med), 4000):
        m, sg = np.clip(med[i:i + 4000, None], 0, 3.9), np.maximum(sig[i:i + 4000, None], 0.01)
        W = np.exp(-0.5 * ((ZG[None] - m) / sg) ** 2); out[i:i + 4000] = (W * s).sum(1) / W.sum(1)
    return out


# ---------------------------------------------------------------- faint-tail N(z) (stacked Gaussian P(z) of LS-matched sources, pooled)
def build_nz():
    f = OUT / 'wl_nz_faint.json'
    if f.exists():
        return json.load(open(f))
    acc = [np.zeros(len(ZG)) for _ in range(len(MAGBINS) - 1)]; cnt = [0] * (len(MAGBINS) - 1)
    for name in OWN_MAP.values():
        lf = config.DATA_DIR / 'photoz_ls' / f'{name}.fits'
        if not lf.exists() or not (OUT / f'{name}_shapes.fits').exists():
            continue
        cl = clusters.CLUSTERS[name]; tab = fits.getdata(OUT / f'{name}_shapes.fits', memmap=False)
        pz = Table.read(lf); pz = pz[(pz['type'] != 'PSF') & np.isfinite(pz['z_phot_median'])]
        fc = np.cos(np.radians(cl['dec'])); d, j = cKDTree(np.c_[pz['ra'] * fc, pz['dec']]).query(np.c_[tab['ra'] * fc, tab['dec']])
        ok = (tab['flags'] == 0) & (d * 3600 < 1.0)
        med = np.asarray(pz['z_phot_median'])[j][ok]; sg = np.maximum((np.asarray(pz['z_phot_u68'])[j][ok] - np.asarray(pz['z_phot_l68'])[j][ok]) / 2, 0.02)
        mg = np.asarray(tab['mag'])[ok]; good = np.isfinite(med) & np.isfinite(sg) & np.isfinite(mg)
        for k in range(len(MAGBINS) - 1):
            s = good & (mg >= MAGBINS[k]) & (mg < MAGBINS[k + 1])
            for m, g in zip(med[s][:3000], sg[s][:3000]):
                p = np.exp(-0.5 * ((ZG - m) / g) ** 2)
                if not (p.sum() > 0):
                    continue
                acc[k] += p / p.sum(); cnt[k] += 1
    res = dict(mag_edges=MAGBINS, zg=ZG.tolist(), n=cnt, nz=[(a / max(c, 1)).tolist() for a, c in zip(acc, cnt)])
    json.dump(res, open(f, 'w')); return res


def sc_from_nz(zl, nz, mag):
    s = sc_grid(zl); k = np.clip(np.searchsorted(nz['mag_edges'], mag, side='right') - 1, 0, len(nz['nz']) - 1)
    # bins with <200 sources fall back to the nearest populated brighter bin
    for kk in range(len(nz['nz'])):
        if nz['n'][kk] < 200:
            k[k == kk] = max(kk - 1, 0)
    mean = np.array([np.sum(np.array(p) * s) / max(np.sum(p), 1e-30) for p in nz['nz']])
    return mean[k], k


# ---------------------------------------------------------------- loaders -> dict(ra,dec,e1,e2,sens,c1,c2,sig,sc,zs,sel,...)
def load_own(stem, zl, hard):
    cl = clusters.CLUSTERS[stem]; ra0, dec0 = cl['ra'], cl['dec']
    tab = fits.getdata(SHAPES_DIR / f'{stem}_shapes{SUF}.fits', memmap=False)
    tab = {k: np.asarray(tab[k]).astype(tab[k].dtype.newbyteorder('=')) for k in tab.dtype.names}
    use = (tab['flags'] == 0)
    n = len(tab['ra']); fc = np.cos(np.radians(dec0)); sc = np.zeros(n); zs = np.full(n, np.nan); matched = np.zeros(n, bool); sel = np.zeros(n, bool)
    lf = config.DATA_DIR / 'photoz_ls' / f'{stem}.fits'
    if lf.exists():
        pz = Table.read(lf); pz = pz[(pz['type'] != 'PSF') & np.isfinite(pz['z_phot_median'])]
        d, j = cKDTree(np.c_[pz['ra'] * fc, pz['dec'] * 1]).query(np.c_[tab['ra'] * fc, tab['dec']])
        matched = d * 3600 < 1.0
        med = np.asarray(pz['z_phot_median'])[j]; lo = np.asarray(pz['z_phot_l68'])[j]; hi = np.asarray(pz['z_phot_u68'])[j]
        sig = np.maximum((hi - lo) / 2, 0.02); ok = matched & np.isfinite(med) & np.isfinite(lo) & np.isfinite(sig)
        sc[ok] = sc_gauss(zl, med[ok], sig[ok]); zs[ok] = med[ok]
        sel = use & ok & (lo > zl)
        if hard:
            sel &= med > zl + 0.1
        pzsrc = 'LS DR9/10 Gaussian P(z)'
    else:   # CLASH Subaru BVRIz photo-z (A209): no LS coverage; Gaussian with sigma = max((zb-zbmin)/2, 0.03(1+zb)) (ASSUMED)
        pz = load_photoz_clash(cl['photoz'])
        d, j = cKDTree(np.c_[pz['ra'] * fc, pz['dec']]).query(np.c_[tab['ra'] * fc, tab['dec']])
        matched = d * 3600 < 1.0
        med = pz['zb'][j]; sig = np.maximum((pz['zb'][j] - pz['zbmin'][j]) / 2, 0.03 * (1 + pz['zb'][j])); lo = med - sig
        ok = matched & np.isfinite(med)
        sc[ok] = sc_gauss(zl, med[ok], sig[ok]); zs[ok] = med[ok]
        sel = use & ok & (lo > zl) & (pz['odds'][j] >= 0.5)    # odds>=0.5: the CLASH catalogue has no usable P(z) for low-odds objects
        if hard:
            sel &= med > zl + 0.1
        pzsrc = 'CLASH BPZ (assumed Gaussian), odds>=0.5'
    nu = 0
    if not hard and lf.exists() and not NOUNM:     # unmatched: faint-tail N(z)
        nz = build_nz(); um = use & ~matched & np.isfinite(tab['mag']) & (tab['mag'] > 22.0)
        sc[um], kk = sc_from_nz(zl, nz, tab['mag'][um]); sel |= um; nu = int(um.sum())
        rng = np.random.default_rng(1); zs_um = np.empty(um.sum())
        for k in np.unique(kk):
            p = np.array(nz['nz'][k]); p = p / p.sum(); m = kk == k; zs_um[m] = rng.choice(ZG, m.sum(), p=p)
        zs[um] = zs_um
    sens = tab['sens']; sig_e = tab['sigma_e']
    # PSF-residual: regression of corrected e on pstar (alpha), selected sample
    w = tab['weight'][sel]; a = []
    for e, p in ((tab['e1'][sel], tab['pstar1'][sel]), (tab['e2'][sel], tab['pstar2'][sel])):
        ok = np.isfinite(e) & np.isfinite(p) & (w > 0); den = np.sum(w[ok] * p[ok] ** 2)
        a.append((float(np.sum(w[ok] * e[ok] * p[ok]) / den), float(1 / np.sqrt(den))) if den > 0 else (np.nan, np.nan))
    return dict(ra=tab['ra'], dec=tab['dec'], e1=tab['e1'], e2=tab['e2'], sens=sens, c1=np.zeros(n), c2=np.zeros(n), sig=sig_e, sc=sc, zs=zs, sel=sel,
                ra0=ra0, dec0=dec0, area=('own', stem), n_usable=int(use.sum()), n_matched=int((use & matched).sum()), n_unmatched_used=nu, alpha=a, pzsrc=pzsrc,
                psf_rms=None)


def load_photoz_clash(fn):
    from shapes.analyze_cluster import load_photoz
    return load_photoz(fn)


def load_hsc(stem, hard):
    with fits.open(HSC_DIR / f'{stem}.fits') as h:
        d, hd = h[1].data, h[1].header
        tab = {k: np.asarray(d[k]).astype(d[k].dtype.newbyteorder('=')) for k in d.columns.names}
    zl, ra0, dec0 = hd['Z_L'], hd['RA0'], hd['DEC0']
    ra_h, dec_h = ra0, dec0                        # cutout centre (area disc); the lensing centre follows data/shear_coverage.csv (catalogue-centre)
    cv = pd.read_csv(config.DATA_DIR / 'shear_coverage.csv').set_index('name'); nm = hd['CLUSTER']
    if nm in cv.index and np.hypot((cv.at[nm, 'ra'] - ra0) * np.cos(np.radians(dec0)), cv.at[nm, 'dec'] - dec0) * 60 > 0.01: ra0, dec0 = float(cv.at[nm, 'ra']), float(cv.at[nm, 'dec'])
    cat = SC.from_table(tab, 'hsc', z_l=zl)
    sc = np.nan_to_num(tab['sigcrit_inv_pdf'], nan=0.0); lo = tab['dnnz_photoz_err68_min']
    sel = (cat.w > 0) & (sc > 0) & np.isfinite(lo) & (lo > zl)
    if hard:
        sel &= tab['dnnz_photoz_median'] > zl + 0.1
    r = np.hypot((tab['i_ra'] - ra_h) * np.cos(np.radians(dec_h)), tab['i_dec'] - dec_h)
    shift = float(np.hypot((ra0 - ra_h) * np.cos(np.radians(dec_h)), dec0 - dec_h))
    return dict(ra=cat.ra, dec=cat.dec, e1=cat.e1, e2=cat.e2, sens=cat.sens, c1=cat.c1, c2=cat.c2, sig=cat.sigma_e, sc=sc, zs=tab['dnnz_photoz_median'], sel=sel,
                ra0=ra0, dec0=dec0, area=('disc', float(np.percentile(r, 99.9)) - shift), n_usable=len(r), n_matched=len(r), n_unmatched_used=0,
                alpha=None, pzsrc='HSC Y3 DNNZ PDF', zl=zl, name=hd['CLUSTER'])


def load_kids(stem, hard):
    with fits.open(KIDS_DIR / f'{stem}.fits') as h:
        d, hd = h[1].data, h[1].header
        tab = {k: np.asarray(d[k]).astype(d[k].dtype.newbyteorder('=')) for k in d.columns.names}
    zl, ra0, dec0 = hd['Z_L'], hd['RA0'], hd['DEC0']
    cat = SC.from_table(tab, 'kids1000', z_l=zl)
    sel = (cat.w > 0) & (cat.sigcrit_inv > 0)
    return dict(ra=cat.ra, dec=cat.dec, e1=cat.e1, e2=cat.e2, sens=cat.sens, c1=cat.c1, c2=cat.c2, sig=1 / np.sqrt(cat.w), sc=cat.sigcrit_inv, zs=cat.z_phot, sel=sel,
                ra0=ra0, dec0=dec0, area=('disc', float(hd['RADIUS_DEG'])), n_usable=len(cat.ra), n_matched=len(cat.ra), n_unmatched_used=0, alpha=None,
                pzsrc='KiDS-1000 SOM n(z) per tomographic bin (only bins >= z_l+0.1)', zl=zl)


# ---------------------------------------------------------------- area
def annulus_area(src, zl, r1, r2, Dl):
    amin2 = np.pi * (r2 ** 2 - r1 ** 2) / Dl ** 2 * (180 * 60 / np.pi) ** 2
    if src['area'][0] == 'own':
        from shapes.analyze_cluster import good_area_fraction
        fr, _ = good_area_fraction(src['area'][1], src['ra0'], src['dec0'], r1, r2, Dl)
    else:
        Rc = np.radians(src['area'][1]) * Dl; fr = float(np.clip((min(Rc, r2) ** 2 - r1 ** 2) / (r2 ** 2 - r1 ** 2), 0, 1)) if Rc > r1 else 0.0
    return fr, amin2 * fr


# ---------------------------------------------------------------- LSS covariance (Limber, halofit; cached P(k,z) grid)
_PK = {}
def lss_cov(zl, zs_sample):
    import camb
    from scipy.special import jv
    zg = np.linspace(0.02, 2.5, 50); ell = np.geomspace(20, 3e4, 240)
    pars = camb.set_params(H0=67.66, ombh2=0.02242, omch2=0.11933, ns=0.9665, As=2.105e-9, WantTransfer=True, NonLinear='NonLinear_both')
    pars.set_matter_power(redshifts=list(zg[::-1]), kmax=60)
    r = camb.get_results(pars)
    if 'P' not in _PK:
        f = config.SHAPES_WORK / 'lss_pk_grid.npz'
        chi = r.comoving_radial_distance(zg)
        if f.exists():
            _PK['P'] = np.load(f)['P']
        else:
            PK = r.get_matter_power_interpolator(nonlinear=True, hubble_units=False, k_hunit=False)
            _PK['P'] = np.array([[np.ravel(PK.P(z, min((l + .5) / c, 59.0)))[0] for z, c in zip(zg, chi)] for l in ell]); np.savez(f, P=_PK['P'])
    chi = r.comoving_radial_distance(zg); H0c = 67.66 / 299792.458; Om = (0.02242 + 0.11933) / 0.6766 ** 2
    chs = r.comoving_radial_distance(np.sort(np.asarray(zs_sample)))
    chs = chs[chs > 0]
    q = np.array([1.5 * Om * H0c ** 2 * (1 + z) * c * np.mean(np.clip(chs - c, 0, None) / chs) for z, c in zip(zg, chi)])
    Pk = np.trapezoid(q ** 2 / chi ** 2 * _PK['P'], chi, axis=1)
    th = EDGES / SC.d_ang(zl)
    K = []
    for a, b in zip(th[:-1], th[1:]):
        t = np.linspace(a, b, 40); K.append(np.array([np.trapezoid(t * jv(2, l * t), t) / ((b ** 2 - a ** 2) / 2) for l in ell]))
    K = np.array(K); return np.einsum('l,il,jl->ij', ell ** 2 * Pk / (2 * np.pi) * np.gradient(np.log(ell)), K, K)


# ---------------------------------------------------------------- estimator
def measure(src, zl, boost=True):
    Dl = SC.d_ang(zl); x, y = SC.tangent_offsets(src['ra'], src['dec'], src['ra0'], src['dec0'])
    R = np.hypot(x, y) * Dl; phi = np.arctan2(y, x)
    s = src['sel'] & np.isfinite(R) & (src['sc'] > 0) & (src['sens'] > 0) & np.isfinite(src['sig']) & (src['sig'] > 0)
    c2p, s2p = np.cos(2 * phi), np.sin(2 * phi)
    et = -(src['e1'] * c2p + src['e2'] * s2p) + (src['c1'] * c2p + src['c2'] * s2p); ex = src['e1'] * s2p - src['e2'] * c2p - (src['c1'] * s2p - src['c2'] * c2p)
    gt, gx = et / src['sens'], ex / src['sens']; var = (src['sig'] / src['sens']) ** 2
    inb = s & (R >= RMIN) & (R < RMAX); bi = np.clip(np.searchsorted(EDGES, R, side='right') - 1, 0, NB - 1)
    sc = src['sc']; S = lambda a, m=inb: np.bincount(bi[m], a[m], minlength=NB)
    a = sc / var; D = S(sc ** 2 / var)
    ok = D > 0; Dn = np.where(ok, D, np.nan)
    dS = S(a * gt) / Dn; dSx = S(a * gx) / Dn; err = 1 / np.sqrt(Dn)
    sbar = D / np.where(S(a) > 0, S(a), np.nan)               # <sc> weight s.t. g_eff = dS * sbar
    wR = S(a * R) / np.where(S(a) > 0, S(a), np.nan)
    n = np.bincount(bi[inb], minlength=NB)
    # boost
    fr = [annulus_area(src, zl, EDGES[i], EDGES[i + 1], Dl) for i in range(NB)]; fr_ref = annulus_area(src, zl, RMAX, RREF, Dl)
    ref = s & (R >= RMAX) & (R < RREF); nref = int(ref.sum())
    ref_note = 'ref 2.2-3.0 Mpc'
    if fr_ref[1] * 0 + fr_ref[0] < 0.3 or nref < 50:
        ref = s & (R >= EDGES[-3]) & (R < RMAX); nref = int(ref.sum()); area_ref = fr[-2][1] + fr[-1][1]; ref_note = 'ref last two bins (outer annulus not covered)'
    else:
        area_ref = fr_ref[1]
    dens = n / np.array([max(f[1], 1e-9) for f in fr]); nrefd = nref / max(area_ref, 1e-9)
    B = dens / nrefd; sB = B * np.sqrt(1 / np.maximum(n, 1) + 1 / max(nref, 1))
    fac = np.where(boost & ((B - 1) > 2 * sB), B, 1.0) if boost else np.ones(NB)
    dSb, errb, dSxb = dS * fac, err * fac, dSx * fac
    g_eff, err_g, gx_eff = dSb * sbar, errb * sbar, dSxb * sbar
    good = np.isfinite(err_g)
    area_tot = sum(f[1] for f in fr)
    # cov
    zsamp = src['zs'][inb][np.isfinite(src['zs'][inb])]; zsamp = np.random.default_rng(0).choice(zsamp, 400) if len(zsamp) > 400 else zsamp
    C = lss_cov(zl, zsamp) if len(zsamp) > 20 else np.zeros((NB, NB))
    Ct = np.diag(np.where(good, err_g, 0) ** 2) + C
    gg = np.where(good, g_eff, 0.0)
    gi = np.where(good)[0]
    try:
        snr_cov = float(np.sqrt(max(gg[gi] @ np.linalg.solve(Ct[np.ix_(gi, gi)], gg[gi]), 0)))
    except np.linalg.LinAlgError:
        snr_cov = np.nan
    snr_quad = float(np.sqrt(np.nansum((g_eff / err_g) ** 2)))
    snr_noboost = float(np.sqrt(np.nansum((dS / err) ** 2)))
    T = 1 / wR; Ts = np.nansum(g_eff * T / err_g ** 2) / np.sqrt(np.nansum(T ** 2 / err_g ** 2))
    Rc = np.sqrt(EDGES[:-1] * EDGES[1:]); info_T = float(np.sqrt(np.nansum((1 / Rc / err) ** 2)))   # signal-independent: S/N of unit-amplitude 1/R DeltaSigma template
    chi2x = float(np.nansum((gx_eff / err_g) ** 2)); dof = int(good.sum())
    # fb = <beta^2>/<beta>^2 in the estimator's weights (sc/var-weighted g, beta ~ sc): g_eff ~ sbar*dS*(1+fb*sbar*Sigma), fb = m3*m1/m2^2 (per-source P(z) width neglected -> slight underestimate)
    w = 1 / var[inb]; q = sc[inb]; m1, m2, m3 = (w * q).sum(), (w * q ** 2).sum(), (w * q ** 3).sum()
    fb = float(m3 * m1 / m2 ** 2) if m2 > 0 else np.nan; beta_mean = float(m2 / m1 / SC.sigcrit_inv(zl, 1e4)[0]) if m2 > 0 else np.nan
    return dict(fb=fb, beta_mean=beta_mean, R_bin=wR.tolist(), R_edges=EDGES.tolist(), g_t=g_eff.tolist(), g_x=gx_eff.tolist(), err=err_g.tolist(), dSigma_t=dSb.tolist(), dSigma_err=errb.tolist(),
                sc_bar=sbar.tolist(), n_bin=n.tolist(), boost=B.tolist(), boost_err=sB.tolist(), boost_applied=fac.tolist(), boost_ref=ref_note,
                cov_total=Ct.tolist(), cov_lss=C.tolist(), n_src=int(inb.sum()), area_arcmin2=float(area_tot), n_per_arcmin2=float(inb.sum() / max(area_tot, 1e-9)),
                snr_quad=snr_quad, snr_noboost=snr_noboost, info_T=info_T, snr_template_1overR=float(Ts), snr_with_lss=snr_cov, chi2_cross=chi2x, dof_cross=dof, chi2x_per_dof=chi2x / max(dof, 1),
                frac_gt_positive=float(np.mean(g_eff[good] > 0)) if good.any() else np.nan, mean_sc=float(np.mean(sc[inb])) if inb.any() else np.nan)


def run(cname, zl_cov, hard=False, tag='_gt_final'):
    if cname in OWN_MAP:
        stem = OWN_MAP[cname]; zl = clusters.CLUSTERS[stem]['z']; src = load_own(stem, zl, hard); route = 'own CFHT/Subaru KSB+ (LS/CLASH P(z))'
        if cname == 'A209':
            route = 'own CLASH Subaru KSB+ 2010 (DES Y3 not retrievable; CLASH photo-z)'
        if cname == 'MACS J0416.1-2403':
            route = 'own CLASH Subaru KSB+ (DES Y3 not retrievable; LS P(z))'
    elif cname in HSC_MAP:
        src = load_hsc(HSC_MAP[cname], hard); zl = src['zl']; route = 'public HSC Y3 shapes + DNNZ PDF'
    elif cname in KIDS_MAP:
        src = load_kids(KIDS_MAP[cname], hard); zl = src['zl']; route = 'public KiDS-1000 shapes'
    else:
        return None
    r = measure(src, zl)
    r.update(cluster=cname, z_l=zl, route=route, pz_source=src['pzsrc'], hard_cut=hard, n_usable=src['n_usable'], n_matched=src['n_matched'], n_unmatched_used=src['n_unmatched_used'],
             alpha_psf=src['alpha'], R_range=[RMIN, RMAX])
    if not hard:
        rh = run(cname, zl_cov, hard=True); r.update(snr_quad_hardcut=rh['snr_quad'], info_T_hardcut=rh['info_T'], n_src_hardcut=rh['n_src'], n_per_arcmin2_hardcut=rh['n_per_arcmin2'])
        json.dump(r, open(OUT / f'{FNAME(cname)}{tag}.json', 'w'), indent=1)
    return r


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('clusters', nargs='*'); ap.add_argument('--hard', action='store_true'); ap.add_argument('--nounm', action='store_true')
    a = ap.parse_args(); NOUNM = a.nounm
    names = a.clusters or list(pd.read_csv(config.DATA_DIR / 'shear_coverage.csv')['name'])
    for n in names:
        try:
            r = run(n, None, hard=a.hard)
        except Exception as e:
            import traceback; traceback.print_exc(); print(n, 'FAILED', repr(e)[:200]); continue
        if r is None:
            print(f'{n}: no data'); continue
        print(f"{n}: n={r['n_src']} ({r['n_per_arcmin2']:.1f}/amin2) S/N quad {r['snr_quad']:.1f} (info_T {r['info_T']:.3g}) cov {r['snr_with_lss']:.1f} chi2x {r['chi2_cross']:.1f}/{r['dof_cross']} boost0 {r['boost'][0]:.2f}")
