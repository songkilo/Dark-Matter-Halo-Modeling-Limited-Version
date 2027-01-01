"""A209 large-R excess study: NFW fits (R cuts, +2-halo, +LSS covariance) and selection variants. python scripts/shapes/a209_largeR.py"""
import sys, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
import config, shear_cat as SC
from astropy.io import fits
from scipy.spatial import cKDTree
from scipy.optimize import minimize_scalar
from scipy.special import jv
from scipy.interpolate import interp1d
from shapes import clusters
from shapes.analyze_cluster import load_photoz
from colossus.cosmology import cosmology as ccos
from colossus.lss import bias as cbias
ccos.setCosmology('planck18'); CC = ccos.getCurrent()
ZL = 0.206; rho_c = config.COSMO.critical_density(ZL).to('Msun/Mpc3').value; h = CC.h
rho_m0 = CC.rho_m(0) * 1e9 * h ** 2          # Msun/Mpc^3 comoving (colossus: Msun h^2/kpc^3)
def cduffy(M): return 5.71 * (M / 2e12) ** -0.084 * (1 + ZL) ** -0.47
def nfw(M, c, R):
    r200 = (3 * M / (4 * np.pi * 200 * rho_c)) ** (1 / 3); rs = r200 / c
    dc = 200 / 3 * c ** 3 / (np.log(1 + c) - c / (1 + c)); x = R / rs; r0 = rho_c * dc * rs
    x = np.maximum(x, 1e-4); x = np.where(np.abs(x - 1) < 1e-4, 1 + 1e-4, x)
    f = np.where(x < 1, np.arccosh(1 / np.minimum(x, .9999999)) / np.sqrt(np.abs(1 - x ** 2)), np.arccos(1 / np.maximum(x, 1.0000001)) / np.sqrt(np.abs(x ** 2 - 1)))
    S = 2 * r0 / (x ** 2 - 1) * (1 - f); hh = np.log(x / 2) + f
    return S, 4 * r0 * hh / x ** 2 - S
# ---- 2-halo (linear, Tinker10 bias): DeltaSigma_2h = b * [mean Sigma(<R) - Sigma(R)] of matter-linear xi
Rg_ = np.geomspace(0.05, 6, 60)
_S = None
def dS2h(M, R):
    global _S
    if _S is None:
        Pi = np.geomspace(1e-2, 150, 400); S = []                  # Mpc/h comoving
        for R0 in Rg_ * (1 + ZL) * h:
            S.append(2 * np.trapezoid(CC.correlationFunction(np.hypot(R0, Pi), ZL), Pi))
        S = np.array(S) / h * rho_m0 * (1 + ZL) ** 2   # physical Msun/Mpc^2
        lr = np.log(Rg_); cum = np.concatenate([[0], np.cumsum(0.5 * (S[1:] * Rg_[1:] ** 2 + S[:-1] * Rg_[:-1] ** 2) * np.diff(lr))])
        _S = (interp1d(lr, S, fill_value='extrapolate'), interp1d(lr, 2 * cum / Rg_ ** 2 + S[0] * 0, fill_value='extrapolate'))
    Mh = M * h; b = cbias.haloBias(Mh, ZL, '200c', model='tinker10')
    return b * (_S[1](np.log(R)) - _S[0](np.log(R)))
# ---- LSS covariance (Limber, halofit, Hoekstra03-style)
def lss_cov(edges, zs, nz_w):
    import camb
    pars = camb.set_params(H0=67.66, ombh2=0.02242, omch2=0.11933, ns=0.9665, As=2.105e-9, WantTransfer=True, NonLinear='NonLinear_both')
    zg = np.linspace(0.02, 1.5, 40); pars.set_matter_power(redshifts=list(zg[::-1]), kmax=60)
    r = camb.get_results(pars); PK = r.get_matter_power_interpolator(nonlinear=True, hubble_units=False, k_hunit=False)
    chi = r.comoving_radial_distance(zg); H0c = 67.66 / 299792.458; Om = (0.02242 + 0.11933) / 0.6766 ** 2
    zs_a = np.sort(np.asarray(zs)); chs = r.comoving_radial_distance(zs_a)
    # q(chi) = 1.5 Om H0c^2 (1+z) chi <(chs-chi)/chs>_sources
    q = np.array([1.5 * Om * H0c ** 2 * (1 + z) * c * np.mean(np.clip(chs - c, 0, None) / chs) for z, c in zip(zg, chi)])
    ell = np.geomspace(20, 3e4, 300)
    Pk = np.array([np.trapezoid(q ** 2 / chi ** 2 * np.array([np.ravel(PK.P(z, min((l + .5) / c, 59.0)))[0] for z, c in zip(zg, chi)]), chi) for l in ell])
    th = edges / (config.COSMO.angular_diameter_distance(ZL).value)   # rad
    K = []
    for a, b in zip(th[:-1], th[1:]):
        t = np.linspace(a, b, 40); K.append(np.array([np.trapezoid(t * jv(2, l * t), t) / ((b ** 2 - a ** 2) / 2) for l in ell]))
    K = np.array(K); return np.einsum('l,il,jl->ij', ell ** 2 * Pk / (2 * np.pi), K, K * 1.0) * np.gradient(np.log(ell))[0] if False else \
        np.array([[np.trapezoid(ell ** 2 * Pk / (2 * np.pi) * K[i] * K[j], np.log(ell)) for j in range(len(K))] for i in range(len(K))])
# ---- selection / binned data
def build(stem, odds=0.8, dz=0.15, magcut=None, rmin=0.25, rmax=3.0):
    cl = clusters.CLUSTERS[stem]; t = fits.getdata(config.SHAPES_OUT / f'{stem}_shapes.fits', memmap=False)
    t = {k: np.asarray(t[k]).astype(t[k].dtype.newbyteorder('=')) for k in t.dtype.names}
    pz = load_photoz(cl['photoz']); f = np.cos(np.radians(cl['dec']))
    d, j = cKDTree(np.c_[pz['ra'] * f, pz['dec']]).query(np.c_[t['ra'] * f, t['dec']])
    mt = d * 3600 < 1; t['z_phot'] = np.where(mt, pz['zb'][j], np.nan); od = np.where(mt, pz['odds'][j], 0)
    sel = (t['flags'] == 0) & mt & (od >= odds) & (t['z_phot'] > ZL + dz)
    if magcut: sel &= (t['mag'] > magcut[0]) & (t['mag'] < magcut[1])
    D = SC.bin_shear(SC.from_table(t, 'own_subaru', z_l=ZL, mask=sel), ZL, cl['ra'], cl['dec'], rmin=rmin, rmax=rmax, nbins=8, dz=dz)
    return D
def gmodel(D, M, c=None, twoh=False):
    c = cduffy(M) if c is None else c; S, dS = nfw(M, c, D.R)
    if twoh: dS = dS + dS2h(M, D.R); S = S   # kappa_2h neglected (Sigma_2h << Sigma_crit)
    g = dS * D.sc_inv / (1 - S * D.sc_inv)
    return np.bincount(D.bin_idx, g * D.ws, 8) / np.bincount(D.bin_idx, D.ws, 8)
def fit(D, C, nbin, twoh=False, free_c=False, cfix=None):
    g, Ci = D.g_t[:nbin], np.linalg.inv(C[:nbin, :nbin])
    def chi(M, c=cfix): r = g - gmodel(D, M, c, twoh)[:nbin]; return float(r @ Ci @ r)
    if not free_c:
        o = minimize_scalar(lambda x: chi(10 ** x), bounds=(13.5, 16.3), method='bounded'); gr = np.linspace(13.5, 16.3, 141)
        cc = np.array([chi(10 ** x) for x in gr]); ok = gr[cc < o.fun + 1]; return 10 ** o.x, 10 ** ok.min(), 10 ** ok.max(), o.fun
    best = min(((chi(10 ** lm, c), lm, c) for lm in np.linspace(14, 16, 41) for c in np.linspace(1.5, 12, 36)))
    return 10 ** best[1], best[2], best[0]
if __name__ == '__main__':
    res = {}
    for stem in ('A209', 'A209_2010'):
        D = build(stem); e = D.err; C0 = np.diag(e ** 2)
        cl = clusters.CLUSTERS[stem]
        pz = load_photoz(cl['photoz']); zsrc = pz['zb'][(pz['odds'] >= 0.8) & (pz['zb'] > ZL + 0.15) & (pz['zb'] < 3)]
        CL = lss_cov(D.edges, np.random.default_rng(0).choice(zsrc, 400), None); C1 = C0 + CL
        r = dict(R=D.R_bin.round(3).tolist(), g=D.g_t.round(4).tolist(), err=e.round(4).tolist(), lss_sig=np.sqrt(np.diag(CL)).round(4).tolist(),
                 lss_corr_adjacent=[round(float(CL[i, i + 1] / np.sqrt(CL[i, i] * CL[i + 1, i + 1])), 2) for i in range(7)])
        for tag, C in (('diag', C0), ('lss', C1)):
            for nb, tw in ((8, False), (8, True), (5, False)):
                M, lo, hi, x2 = fit(D, C, nb, tw); r[f'{tag}_n{nb}_2h{int(tw)}'] = dict(M=f'{M:.3g}', lo=f'{lo:.2g}', hi=f'{hi:.2g}', chi2=round(x2, 1), dof=nb - 1)
        M, c, x2 = fit(D, C1, 8, False, True); r['lss_freec'] = dict(M=f'{M:.3g}', c=round(c, 1), chi2=round(x2, 1))
        r['M2h_dS_at'] = {str(R): float(dS2h(1.4e15, np.array([R]))[0]) for R in (1.0, 2.0, 2.6)}
        M, lo, hi, x2 = fit(D, C1, 8, cfix=2.7); r['lss_c2.7_n8'] = dict(M=f'{M:.3g}', lo=f'{lo:.2g}', hi=f'{hi:.2g}', chi2=round(x2, 1))
        M, lo, hi, x2 = fit(D, C1, 5, cfix=2.7); r['lss_c2.7_n5'] = dict(M=f'{M:.3g}', lo=f'{lo:.2g}', hi=f'{hi:.2g}', chi2=round(x2, 1))
        r['variants'] = {}
        for odds, dz, mc in ((0.8, .15, None), (0.5, .15, None), (0.9, .3, None), (0.95, .5, None), (0.8, .15, (22.5, 25.0)), (0.8, .15, (23.5, 26.5)), (0.8, .15, (22.0, 24.0))):
            Dv = build(stem, odds, dz, mc); Cv = np.diag(Dv.err ** 2) + CL; sb = float(np.average(1 / Dv.sc_inv * 0 + Dv.sc_inv, weights=Dv.ws))
            row = dict(N=int(Dv.n_sel), g=Dv.g_t.round(3).tolist(), sc_inv_mean=f'{sb:.2e}')
            for nb in (8, 5): M, lo, hi, x2 = fit(Dv, Cv, nb); row[f'n{nb}'] = (f'{M:.3g}', round(x2, 1))
            M, lo, hi, x2 = fit(Dv, Cv, 8, cfix=2.7); row['c2.7'] = (f'{M:.3g}', round(x2, 1)); r['variants'][f'o{odds}_dz{dz}_mag{mc}'] = row
        res[stem] = r; print(stem, 'done')
    json.dump(res, open(config.SHAPES_OUT / 'A209_largeR.json', 'w'), indent=1)
