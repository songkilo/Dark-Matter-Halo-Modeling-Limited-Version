"""Path A model: reduced tangential shear g_t = gamma_t/(1-kappa) from DM + stars + gas, Gaussian likelihood on
radially binned shear, dynesty evidence.  Units Mpc, Msun.  DM reuses profiles.py (Sigma via Model.sigma);
Sigma-bar(<R) comes from a log-grid cumulative integral (`sigma_bar`), validated vs Wright & Brainerd (2000)
in tests/test_shear.py.

M200 convention: logM200 is the M200 of the DARK-MATTER component (profiles.from_M200_c); stars and gas are
added on top and are NOT included in it.
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import special
import dynesty

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
import config
from profiles import MODELS, Beta, NFW, from_M200_c, rho_crit
from shear_cat import ShearData

# ------------------------------------------------------------------ constants
MP_MSUN = 8.4089e-58                 # proton mass [Msun]   (1.67262e-24 g / 1.98841e33 g)
MPC_CM = 3.0856776e24
MU_E = 1.17                          # mean mass per electron / m_p (assumption; TODO confirm convention used by gas sources)
NE_TO_RHO = MU_E * MP_MSUN * MPC_CM ** 3   # rho_gas0 [Msun/Mpc^3] = NE_TO_RHO * n_e0 [cm^-3]


# ------------------------------------------------------------------ projected-mass helpers
def sigma_bar(sig, Rg):
    """Mean enclosed Sigma-bar(<R) on log-spaced grid Rg from Sigma(Rg): 2/R^2 int_0^R Sigma R' dR'.
    Inner piece below Rg[0] approximated with constant Sigma(Rg[0])."""
    f = sig * Rg ** 2
    lnR = np.log(Rg)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(lnR))])
    return 2 * (cum + 0.5 * f[0]) / Rg ** 2


def hernquist_sigma(R, M, a):
    """Projected Hernquist surface density (analytic). Offset s=1 by 1e-4 to avoid 0/0."""
    s = np.asarray(R, float) / a
    s = np.where(np.abs(s - 1) < 1e-4, 1 + 1e-4, s)
    lo = s < 1
    X = np.where(lo, np.arccosh(1 / np.where(lo, s, 0.5)) / np.sqrt(np.where(lo, 1 - s * s, 1.0)),
                 np.arccos(1 / np.where(lo, 2.0, s)) / np.sqrt(np.where(lo, 1.0, s * s - 1)))
    return M / (2 * np.pi * a * a) * ((2 + s * s) * X - 3) / (1 - s * s) ** 2


def nfw_sigma_lens(R, rho_s, r_s):
    return rho_s * r_s * NFW.sigma_t(np.asarray(R, float) / r_s)


def beta_gas_sigma(R, n_e0, rc, beta):
    """Projection (to infinity) of rho_gas = NE_TO_RHO n_e0 [1+(r/rc)^2]^(-3 beta/2)."""
    return NE_TO_RHO * n_e0 * rc * Beta.sigma_t(np.asarray(R, float) / rc, beta)


# ------------------------------------------------------------------ Wright & Brainerd (2000) analytic NFW
def nfw_wb00(R, rho_s, r_s):
    """Analytic NFW Sigma(R), Sigma-bar(<R), Delta-Sigma = Sigma-bar - Sigma.
    Formulae from Wright & Brainerd 2000, ApJ 534, 34.
    Returns (Sigma, Sigma_bar, DeltaSigma)."""
    x = np.asarray(R, float) / r_s
    x = np.where(np.abs(x - 1) < 1e-7, 1 + 1e-7, x)
    lo = x < 1
    xl, xg = np.where(lo, x, 0.5), np.where(lo, 2.0, x)
    F = np.where(lo, np.arccosh(1 / xl) / np.sqrt(1 - xl ** 2), np.arccos(1 / xg) / np.sqrt(xg ** 2 - 1))
    sig = 2 * rho_s * r_s / (x ** 2 - 1) * (1 - F)
    sbar = 4 * rho_s * r_s / x ** 2 * (np.log(x / 2) + F)
    return sig, sbar, sbar - sig


# ------------------------------------------------------------------ stellar model (published prescriptions; see docs/path_a_fitter.md)
# BCG and satellite stellar masses: Kravtsov, Vikhlinin & Meshcheryakov 2018, Astron. Lett. 44, 8 (doi:10.1134/S1063773717120015),
# calibrated on 20 clusters (M500 ~ 6e13-1e15), Chabrier IMF, stellar mass of satellites within R500, M500 w.r.t. rho_crit.
# NO redshift evolution is included (sample is low-z); the dlog_star nuisance (N(0, 0.2 dex)) absorbs this.
KVM_BCG = (12.24, 0.33)    # log M*_BCG = 12.24 + 0.33 (log M500 - 14.5)  [KVM18 Table 2, 21 clusters; scatter 0.17 dex]
KVM_SAT = (12.52, 0.75)    # KVM18 Table 2 (21 clusters): sat 12.52+-0.03, slope 0.75+-0.085, scatter 0.10 (verified vs arXiv:1401.7329;
                           # BCG+sat sums to Table-2 total 12.71 at M500=10^14.5)
C_DM_FOR_M500 = 4.0        # fixed NFW c200 used ONLY for the M200 -> M500 conversion (~0.05 dex sensitivity for c=3..5)
C_SAT = 2.36               # Zenteno+2016 (MNRAS 462, 830; doi:10.1093/mnras/stw1649) abstract: stacked NFW concentration of the total
                           # galaxy number-density profile, +0.38/-0.35, 26 SPT clusters 0.1<z<1.13. c = R200c/rs with R200c = 200 rho_crit(z) (verified in arXiv:1603.05981 text; later 74-cluster Hennig+17 gives 3.59 for lower masses).
# BCG size-luminosity relation: Bernardi+2007 (AJ 133, 1741; arXiv:astro-ph/0607117) Eq. 1, SDSS r-band E/S0 BCGs, H0=70:
# log10 Re[kpc] = -0.885 (Mr+21)/2.5 + 0.230 (Re ~ L^0.885). Converted with ASSUMED Chabrier M*/L_r = 3 (passive z~0.2; +-0.1 dex),
# Mr_sun = 4.64: log Re = -8.846 + 0.885 log L_r. Extrapolated to Mr ~ -25 (outer envelope/ICL included in Re, so a is generous).
BCG_YR = 3.0; MR_SUN = 4.64


def _m_nfw(x):
    return np.log1p(x) - x / (1 + x)


def m500_of(logM200):
    """(logM500, r500/r200) for an NFW halo of fixed c200 = C_DM_FOR_M500 (both w.r.t. rho_crit(z); z-independent)."""
    from scipy.optimize import brentq
    c = C_DM_FOR_M500
    f = lambda x: _m_nfw(x) / x ** 3 / (_m_nfw(c) / c ** 3) - 2.5     # mean density ratio 500/200
    x = brentq(f, 0.05, c)
    return np.asarray(logM200, float) + np.log10(_m_nfw(x) / _m_nfw(c)), x / c


def shmr(logM200):
    """Stellar masses (log10 Msun, Chabrier) vs M200: returns (logM_BCG, logM_sat), satellites counted within R500.
    Kravtsov+2018 relations in M500, with M200 -> M500 via an NFW (c=4) conversion."""
    x = m500_of(logM200)[0] - 14.5
    return KVM_BCG[0] + KVM_BCG[1] * x, KVM_SAT[0] + KVM_SAT[1] * x


def bcg_size_a(logM_bcg, r200=None):
    """Hernquist scale a_H [Mpc] of the BCG from the Bernardi+07 R_e-L relation (see BCG_YR); R_e = 1.8153 a (2D half-light radius of a Hernquist sphere). r200 unused."""
    logL = np.asarray(logM_bcg, float) - np.log10(BCG_YR)
    Mr = MR_SUN - 2.5 * logL
    return 1e-3 * 10 ** (-0.885 * (Mr + 21) / 2.5 + 0.230) / 1.8153


def r200_of(logM200, z):
    return (3 * 10 ** logM200 / (4 * np.pi * 200 * rho_crit(z))) ** (1 / 3)


def star_sigma(R, logM200, dlog, z):
    """BCG Hernquist + satellite NFW-like projected stellar mass density [Msun/Mpc^2]; amplitude offset dlog (dex).
    Satellite NFW-like profile (c = r200/r_s = C_SAT) is normalised so M*_sat sits inside R500."""
    lb, ls = shmr(logM200)
    Mb, Ms = 10 ** (lb + dlog), 10 ** (ls + dlog)
    r200 = r200_of(logM200, z)
    a = bcg_size_a(lb, r200)
    rs = r200 / C_SAT
    x500 = m500_of(logM200)[1] * C_SAT
    rho_s = Ms / (4 * np.pi * rs ** 3 * _m_nfw(x500))
    return hernquist_sigma(R, Mb, a) + nfw_sigma_lens(R, rho_s, rs)


# ------------------------------------------------------------------ gas priors from data/gas_beta_params.csv
GAS_UNCONSTRAINED = dict(logne=(-2.2, 0.5), logrc=(-0.9, 0.3), beta=(0.65, 0.15))   # (mu, sigma) wide, PLACEHOLDER
GAS_FLOOR = dict(logne=0.10, logrc=0.10, beta=0.05)    # floors on prior widths (model-dependence of literature fits)


def load_gas_prior(cluster, csv=None):
    """Return dict name -> (mu, sigma) for logne (log10 cm^-3), logrc (log10 Mpc), beta; falls back per-parameter to
    the wide 'unconstrained' prior when the CSV has no verified value (flag in out['constrained'])."""
    csv = csv or config.DATA_DIR / 'gas_beta_params.csv'
    df = pd.read_csv(csv)
    key = config._norm(cluster)
    row = df[df['name'].map(config._norm) == key]
    out = {k: v for k, v in GAS_UNCONSTRAINED.items()}
    got = dict(logne=False, logrc=False, beta=False)
    if len(row) and row.iloc[0]['status'] == 'verified':
        r = row.iloc[0]
        if np.isfinite(r['n_e0_cm3']) and r['n_e0_cm3'] > 0:
            fe = r['n_e0_err'] / r['n_e0_cm3'] / np.log(10) if np.isfinite(r['n_e0_err']) else 0.0
            out['logne'] = (np.log10(r['n_e0_cm3']), max(fe, GAS_FLOOR['logne'])); got['logne'] = True
        if np.isfinite(r['rc_kpc_planck18']):
            ec = r['rc_err_kpc_orig'] / r['rc_kpc_orig'] / np.log(10) if (
                np.isfinite(r.get('rc_err_kpc_orig', np.nan)) and np.isfinite(r.get('rc_kpc_orig', np.nan))) else 0.0
            out['logrc'] = (np.log10(r['rc_kpc_planck18'] / 1e3), max(ec, GAS_FLOOR['logrc'])); got['logrc'] = True
        if np.isfinite(r['beta']):
            eb = r['beta_err'] if np.isfinite(r['beta_err']) else 0.0
            out['beta'] = (r['beta'], max(eb, GAS_FLOOR['beta'])); got['beta'] = True
    out['constrained'] = got
    return out


# ------------------------------------------------------------------ the fit problem
def _u(lo, hi): return ('u', lo, hi)
def _n(mu, sig, lo, hi): return ('n', mu, sig, lo, hi)


class ShearProblem:
    """dm in {'nfw','gnfw','einasto','burkert','beta'}.  stars/gas toggles.  gas_prior: dict from load_gas_prior
    (None -> unconstrained).  cov_extra: optional (nbin,nbin) additive covariance (LSS placeholder; None now)."""

    def __init__(self, data: ShearData, dm='nfw', stars=True, gas=True, gas_prior=None, cov_extra=None, ngrid=300,
                 star_sigma_dex=0.2):
        self.d, self.dm, self.stars, self.gas = data, dm, stars, gas
        self.z = data.z_l
        self.model = None if dm == 'beta' else MODELS[dm]
        spec = [('logM200', _u(13.0, 16.0))]
        if dm == 'beta':
            spec += [('log10_rc', _u(-2.0, 0.0)), ('beta', _u(0.4, 2.0))]
        else:
            spec += [('log10_c', _u(0.0, 1.3))]
            if dm == 'gnfw': spec += [('gamma', _u(0.0, 1.9))]
            if dm == 'einasto': spec += [('alpha', _u(0.05, 0.6))]
        self.nm = len(spec)
        if stars:
            spec += [('dlog_star', _n(0.0, star_sigma_dex, -5 * star_sigma_dex, 5 * star_sigma_dex))]
        if gas:
            gp = gas_prior or {k: v for k, v in GAS_UNCONSTRAINED.items()}
            spec += [('logne', _n(*gp['logne'], gp['logne'][0] - 4 * gp['logne'][1], gp['logne'][0] + 4 * gp['logne'][1])),
                     ('logrc', _n(*gp['logrc'], gp['logrc'][0] - 4 * gp['logrc'][1], gp['logrc'][0] + 4 * gp['logrc'][1])),
                     ('beta', _n(*gp['beta'], max(0.36, gp['beta'][0] - 4 * gp['beta'][1]), gp['beta'][0] + 4 * gp['beta'][1]))]
        self.spec, self.names, self.k = spec, [s[0] for s in spec], len(spec)
        self.ig = self.names.index('logne') if gas else None
        # grids
        self.Rg = np.geomspace(1e-4, 1.05 * data.edges[-1], ngrid)
        self.lnRg, self.lnR = np.log(self.Rg), np.log(data.R)
        self.cov = np.diag(data.err ** 2) + (0 if cov_extra is None else cov_extra)
        self.cinv = np.linalg.inv(self.cov)

    # ---- priors
    def ptform(self, u):
        out = np.empty(self.k)
        for i, (nm, p) in enumerate(self.spec):
            if p[0] == 'u':
                out[i] = p[1] + u[i] * (p[2] - p[1])
            else:
                _, mu, sg, lo, hi = p
                a, b = special.ndtr((lo - mu) / sg), special.ndtr((hi - mu) / sg)
                out[i] = mu + sg * special.ndtri(a + u[i] * (b - a))
        return out

    # ---- model
    def dm_native(self, th):
        lm = th[0]
        if self.dm == 'beta':
            rc, b = 10 ** th[1], th[2]
            r200 = r200_of(lm, self.z)
            if rc > 0.5 * r200:
                return None
            return (10 ** lm / (4 * np.pi * rc ** 3 * Beta.mt(r200 / rc, b)), rc, b)
        shape = th[2] if self.dm in ('gnfw', 'einasto') else None
        return from_M200_c(self.model, lm, 10 ** th[1], shape, self.z)

    def sigma_components(self, th, R=None):
        """dict of Sigma(R) on grid (R=None -> self.Rg)."""
        R = self.Rg if R is None else R
        p = self.dm_native(th)
        if p is None:
            return None
        mdl = Beta if self.dm == 'beta' else self.model
        comp = {'dm': mdl.sigma(R, p)}
        i = self.nm
        if self.stars:
            comp['stars'] = star_sigma(R, th[0], th[i], self.z); i += 1
        if self.gas:
            comp['gas'] = beta_gas_sigma(R, 10 ** th[i], 10 ** th[i + 1], th[i + 2])
        return comp

    def gt_galaxies(self, th, comps=None):
        """Reduced shear at each galaxy radius (None if parameters rejected)."""
        comp = comps or self.sigma_components(th)
        if comp is None:
            return None
        sig = sum(comp.values())
        if not np.all(np.isfinite(sig)) or np.any(sig <= 0):
            return None
        sb = sigma_bar(sig, self.Rg)
        S = np.exp(np.interp(self.lnR, self.lnRg, np.log(sig)))
        Sb = np.exp(np.interp(self.lnR, self.lnRg, np.log(sb)))
        sc = self.d.sc_inv
        kappa, gam = S * sc, (Sb - S) * sc
        return gam / (1 - kappa)

    def predict(self, th):
        g = self.gt_galaxies(th)
        if g is None:
            return None
        d = self.d
        nb = len(d.err)
        return np.bincount(d.bin_idx, d.ws * g, minlength=nb) / np.bincount(d.bin_idx, d.ws, minlength=nb)

    def logl(self, th):
        m = self.predict(th)
        if m is None or not np.all(np.isfinite(m)):
            return -1e300
        r = self.d.g_t - m
        return float(-0.5 * r @ self.cinv @ r)


# ------------------------------------------------------------------ sampling
def run_fit(pr: ShearProblem, nlive=150, dlogz=0.2, seed=0, nsamp=2000):
    rng = np.random.default_rng(seed)
    sam = dynesty.NestedSampler(pr.logl, pr.ptform, pr.k, nlive=nlive, bound='multi', sample='rwalk', rstate=rng)
    sam.run_nested(dlogz=dlogz, print_progress=False)
    res = sam.results
    w = np.exp(res.logwt - res.logz[-1]); w /= w.sum()
    idx = rng.choice(len(w), nsamp, p=w)
    s = res.samples[idx]
    q = {n: np.percentile(s[:, j], [16, 50, 84]) for j, n in enumerate(pr.names)}
    best = res.samples[np.argmax(res.logl)]
    return dict(lnZ=float(res.logz[-1]), lnZerr=float(res.logzerr[-1]), q=q, samples=s, best=best,
                maxlogl=float(res.logl.max()), ncall=int(res.ncall.sum()), names=pr.names)
