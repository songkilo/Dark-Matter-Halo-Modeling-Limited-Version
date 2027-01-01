"""Total predicted reduced tangential shear per cluster + Gaussian log-likelihood (numpy only).
g_t = sc*DS / (1 - fb*sc*S),  DS = DS_DM(cen+mis) + DS_2h + DS_gas + DS_star,  S = Sigma_DM(+mis+2h).
sc = <Sigma_crit^-1> (gt json 'sc_bar', x(1+dlnsc/dz*dz) for photo-z shift), fb = <beta^2>/<beta>^2 (Seitz&Schneider 97).
Gas/star: components json block 'baryons' (DS and Sigma in the bins, mean Sigma(<R), 3D gas mass; their kappa is included in 1-kappa); their (hi84-lo16)/2 errors enter as
fully-correlated rank-1 covariance terms (simplest correct for an unknown scalar amplitude). Multiplicative bias m: g*(1+m).
Units Mpc, Msun. NOT fitted here: theta is given."""
import os, sys, json
from pathlib import Path
from functools import lru_cache
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
import config, profiles as P
from shear_cat import sigcrit_inv, d_ang
from scipy.optimize import brentq

RG = np.logspace(-3, 1.3, 260)          # Mpc, fine grid for projections
_PHI = np.linspace(0, np.pi, 33)[:-1] + np.pi / 64


def _mean_in(R, S):
    """Mean Sigma inside R on grid (S on R grid), start-cap pi R0^2 S0."""
    c = np.concatenate([[np.pi * R[0] ** 2 * S[0]], np.pi * R[0] ** 2 * S[0] + np.cumsum(
        0.5 * (R[1:] * S[1:] + R[:-1] * S[:-1]) * 2 * np.pi * np.diff(R))])
    return c / (np.pi * R ** 2)


def _miscentre(S, f, sig):
    """Rayleigh-offset smoothed Sigma on RG (azimuth + radial quantile nodes)."""
    ro = sig * np.sqrt(-2 * np.log1p(-(np.arange(24) + 0.5) / 24))
    lS = lambda r: np.interp(np.log(r), np.log(RG), S)
    out = np.zeros_like(S)
    for r0 in ro:
        rr = np.sqrt(RG[:, None] ** 2 + r0 ** 2 - 2 * RG[:, None] * r0 * np.cos(_PHI))
        out += lS(np.maximum(rr, RG[0])).mean(1)
    return (1 - f) * S + f * out / len(ro)


@lru_cache(None)
def _twohalo_unit(z):
    """DS of unit-bias linear 2-halo term (physical Msun/Mpc^2, on RG) via colossus xi_lin."""
    from colossus.cosmology import cosmology
    cosmo = cosmology.setCosmology('planck18'); h = cosmo.h
    chi = np.logspace(-3, 2.2, 300)                         # comoving Mpc
    Rc = RG * (1 + z)
    r = np.sqrt(Rc[:, None] ** 2 + chi[None] ** 2)
    xi = cosmo.correlationFunction(np.maximum(r.ravel() * h, 1.001e-3), z).reshape(r.shape)
    rho_m = cosmo.Om0 * cosmo.rho_c(0) * 1e9 * h ** 2       # Msun/Mpc^3 comoving (rho_c in h^2Msun/kpc^3)
    S = 2 * rho_m * np.trapezoid(xi, chi, axis=1) * (1 + z) ** 2
    return _mean_in(RG, S) - S, S


def _bias(M, z):
    from colossus.lss import bias
    return float(bias.haloBias(M * config.COSMO.h, z, "200c", model="tinker10"))


def _dlnsc_dz(zl, sc):
    f = lambda z: sigcrit_inv(zl, z)[0] - sc
    try:
        zs = brentq(f, zl + 1e-3, 6.0)
    except ValueError:
        return 0.0
    return float(np.log(sigcrit_inv(zl, zs + .01)[0] / sigcrit_inv(zl, zs - .01)[0]) / .02)


def _load_thE(name):
    """(theta_E arcsec, err, z_s) from data/sl/theta_E.csv or None. A1758 (z_s=9, 'not comparable' to the z_s=2 convention;
    no trivial conversion without a mass model) is dropped."""
    import csv
    for r in csv.DictReader(open(ROOT / 'data/sl/theta_E.csv')):
        if r['cluster'] == name and 'not comparable' not in r['note']:
            return float(r['theta_E_arcsec']), float(r['err']), float(r['z_source'])


def _baryon_sigma_bar(cl):
    """Mean baryon (gas+star) Sigma(<R) [Msun/Mpc2] on RG from the projected gas and star models (components json 'baryons')."""
    if cl.gas_sbar is not None: return cl.gas_sbar + cl.star_sbar
    # component files without inner bins: power-law extrapolation of the inner 3 WL bins (overestimates the gas at R < 0.2 Mpc by factors 2-4)
    if getattr(cl, '_sb', None) is not None: return cl._sb
    d = cl.ds_gas + cl.ds_star; n = min(3, len(d)); ok = d[:n] > 0
    if ok.sum() < 2: cl._sb = np.zeros_like(RG); return cl._sb
    sl = np.polyfit(np.log(cl.R[:n][ok]), np.log(d[:n][ok]), 1)[0]; s_ = float(np.clip(-sl, 0.3, 1.8))
    ds = d[:n][ok][0] * (RG / cl.R[:n][ok][0]) ** (-s_)
    cl._sb = 2 * ds / s_; return cl._sb


def theta_E_model(cl, th, model='nfw', baryons=True):
    """Outermost R [arcsec] where mean Sigma_tot(<R) = Sigma_crit(z_l,z_s), Sigma_tot = DM(+mis+2h) + gas + stars; 0 if mean kappa < 1 everywhere.
    Baryon Sigma(<R) reconstructed from the stored baryon DS bins by a power-law closure (_baryon_sigma_bar); baryons=False -> DM only."""
    Sm = _ds_sigma(cl, th, model)[1]
    Sb = _mean_in(RG, Sm) + (_baryon_sigma_bar(cl) if baryons else 0)
    k = Sb * sigcrit_inv(cl.z, cl.thE[2])[0] - 1
    j = np.nonzero(k >= 0)[0]
    if len(j) == 0: return 0.0
    j = j[-1]
    R = RG[j] if j == len(RG) - 1 else np.exp(np.interp(0, [k[j + 1], k[j]], np.log(RG[[j + 1, j]])))
    return float(R / d_ang(cl.z) * 206264.806)


class Cluster:
    """Loads gt_final + components json. fb: <beta^2>/<beta>^2 read from gt json 'fb' (wl_final.py); 1.0 + warning if absent."""
    def __init__(self, name, gt_file=None, fb=None):
        self.name = name
        V2 = '_v2' if os.environ.get('DM_V2') else ''     # DM_V2=1: v2 cut (gt_v2 + components_v2)
        g = json.load(open(gt_file or ROOT / 'outputs/shapes' / f'{name}_gt_{"v2" if V2 else "final"}.json'))
        c = json.load(open(ROOT / 'outputs/dm_isolation' / f'components_{name}{V2}.json'))
        _rm = config.R_INNER_MIN.get(g.get('cluster'), 0.0) if hasattr(config, 'R_INNER_MIN') else 0.0
        assert not _rm or np.min(g['R_bin']) >= _rm, f'{name}: gt json not cut at R_INNER_MIN={_rm} (run scripts/shapes/rcut.py)'
        self.z = g['z_l']; self.R = np.array(g['R_bin']); self.sc = np.array(g['sc_bar'])
        self.g, self.cov = np.array(g['g_t']), np.array(g['cov_total'])
        if fb is None and 'fb' not in g:
            import warnings; warnings.warn(f'{name}: no fb in gt json, using 1.0'); fb = 1.0
        self.fb = g['fb'] if fb is None else fb
        b = c.get('baryons')
        if b is None:
            import warnings; warnings.warn(f'{name}: component file without baryon profiles, approximate baryons used')
            self.ds_gas, self.ds_star = np.array(c['g_gas']['med']) / self.sc, np.array(c['g_star']['med']) / self.sc
            self.Sb = np.zeros_like(self.ds_gas); self.gas_sbar = self.star_sbar = self.gas_m3 = None
        else:
            self.ds_gas, self.ds_star, self.Sb = (np.array(b[q]) for q in ('ds_gas', 'ds_star', 'sigma_b')); x = np.log(b['R_Mpc'])
            self.gas_sbar, self.star_sbar = (np.exp(np.interp(np.log(RG), x, np.log(b[q]))) for q in ('gas_sbar', 'star_sbar'))
            self.gas_m3 = (np.array(b['r3_Mpc']), np.array(b['gas_m3']))
        e = lambda k: 0.5 * (np.array(c[k]['hi84']) - np.array(c[k]['lo16']))
        self.eg, self.es = e('g_gas'), e('g_star')
        self.dlnsc = _dlnsc_dz(self.z, float(np.median(self.sc)))
        self.C = self.cov + np.outer(self.eg, self.eg) + np.outer(self.es, self.es)
        self.thE = _load_thE(name)
        self.Cinv = np.linalg.inv(self.C); self.logdet = np.linalg.slogdet(self.C)[1]


def zero_baryons(cl):
    """remove gas and stars from the model (total-mass and no-baryon variants)"""
    cl.ds_gas, cl.ds_star, cl.Sb = (np.zeros_like(cl.ds_gas) for _ in range(3)); cl.gas_sbar, cl.star_sbar = np.zeros_like(RG), np.zeros_like(RG); cl.gas_m3 = None; return cl


def _ds_sigma(cl, th, model):
    """DM(+mis+2h) DS and Sigma on RG."""
    mod = P.MODELS[model]
    p = P.from_M200_c(mod, th['logM200'], th['c'], th.get('shape'), cl.z)
    S = mod.sigma(RG, p)
    Sm = _miscentre(S, th.get('f_mis', 0.0), th.get('sig_off', 0.05)) if th.get('f_mis', 0) > 0 else S
    ds = _mean_in(RG, Sm) - Sm
    if th.get('b2h_scale', 1.0) > 0:
        d2, S2 = _twohalo_unit(round(cl.z, 3))
        b = _bias(10 ** th['logM200'], cl.z) * th.get('b2h_scale', 1.0)
        # smooth join: take 2h only beyond where it exceeds nothing special; additive linear (document: no 1h/2h blending)
        ds, Sm = ds + b * d2, Sm + b * S2
    return ds, Sm


def predict(cl, th, model='nfw'):
    """th: logM200, c (c_m2), shape (None for nfw/burkert), f_mis, sig_off (Mpc), m, dz, [b2h_scale=1]."""
    ds, Sm = _ds_sigma(cl, th, model)
    i = lambda a: np.interp(np.log(cl.R), np.log(RG), a)
    sc = cl.sc * (1 + cl.dlnsc * th.get('dz', 0.0))
    DS = i(ds) + cl.ds_gas + cl.ds_star
    return (1 + th.get('m', 0.0)) * sc * DS / (1 - cl.fb * sc * (i(Sm) + cl.Sb))


def loglike(cl, th, model='nfw', use_sl=False):
    r = cl.g - predict(cl, th, model)
    ll = -0.5 * (r @ cl.Cinv @ r + cl.logdet + len(r) * np.log(2 * np.pi))
    if use_sl and cl.thE:   # opt-in Einstein-radius term (theta_E_model=0 if no critical curve)
        ll -= 0.5 * ((theta_E_model(cl, th, model) - cl.thE[0]) / cl.thE[1]) ** 2
    return ll
