"""Spherical DM profiles: rho, M(<r), projected Sigma, derived quantities. Units Mpc, Msun."""
import sys, time
from pathlib import Path
import numpy as np
import astropy.units as u
from scipy import special, optimize
from scipy.interpolate import CubicSpline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

TABLE_DIR = config.OUT_DIR / 'tables'
TABLE_DIR.mkdir(parents=True, exist_ok=True)
LOGX = np.linspace(-4, 3, 400)          # log10 X grid of tables
GAMMA_GRID = np.linspace(0, 2, 81)
ALPHA_GRID = np.linspace(0.05, 0.6, 60)
_FINE = np.linspace(-4, 3, 6001)         # fine log10 X grid for fast linear interpolation

# ---------------------------------------------------------------- projection integrator
_gx, _gw = np.polynomial.legendre.leggauss(16)
_edges = np.linspace(0, 1, 41)
_U = (_edges[:-1, None] + np.diff(_edges)[:, None] * (_gx + 1) / 2).ravel()
_W = (np.diff(_edges)[:, None] * _gw / 2 * np.ones(16)).ravel()


def project(rho, X, rmax=1e6):
    """Sigma/(rho_s r_s) = 2 int rho(sqrt(X^2+l^2)) dl, l = X sinh t (Gauss-Legendre in t)."""
    X = np.atleast_1d(np.asarray(X, float))
    tmax = np.arccosh(rmax / X)
    r = X[:, None] * np.cosh(tmax[:, None] * _U)
    return 2 * tmax * np.sum(rho(r) * r * _W, axis=1)


# ---------------------------------------------------------------- dimensionless densities
def nfw_rho(x, s=None): return 1 / (x * (1 + x) ** 2)
def gnfw_rho(x, g): return x ** -g * (1 + x) ** (g - 3)
def beta_rho(x, b): return (1 + x * x) ** (-1.5 * b)
def ein_rho(x, a): return np.exp(-(2 / a) * (x ** a - 1))
def burk_rho(x, s=None): return 1 / ((1 + x) * (1 + x * x))


def _build_tables():
    t0 = time.time()
    X = 10 ** LOGX
    g = np.array([np.log(project(lambda r, g=g: gnfw_rho(r, g), X)) for g in GAMMA_GRID])
    a = np.array([np.log(project(lambda r, a=a: ein_rho(r, a), X)) for a in ALPHA_GRID])
    b = np.log(project(burk_rho, X))
    np.savez(TABLE_DIR / 'gnfw.npz', logT=g)
    np.savez(TABLE_DIR / 'einasto.npz', logT=a)
    np.savez(TABLE_DIR / 'burkert.npz', logT=b)
    print(f'[profiles] built Sigma tables in {time.time() - t0:.1f} s')
    return g, a, b


def _load_tables():
    fs = [TABLE_DIR / f for f in ('gnfw.npz', 'einasto.npz', 'burkert.npz')]
    if all(f.exists() for f in fs):
        return [np.load(f)['logT'] for f in fs]
    return _build_tables()


_TG, _TE, _TB = _load_tables()


class _Table:
    def __init__(self, logT, grid):
        self.grid = grid
        self.spl = CubicSpline(grid, logT, axis=0) if grid is not None else None
        self.logT = logT

    def __call__(self, X, shape=None):
        if self.grid is None:
            col = self.logT
        else:
            col = self.spl(np.clip(shape, self.grid[0], self.grid[-1]))
        fine = CubicSpline(LOGX, col)(_FINE)
        lx = np.log10(np.maximum(X, 1e-300))
        out = np.interp(lx, _FINE, fine)
        lo = (col[1] - col[0]) / (LOGX[1] - LOGX[0])
        hi = (col[-1] - col[-2]) / (LOGX[-1] - LOGX[-2])
        out = out + np.where(lx < LOGX[0], lo * (lx - LOGX[0]), 0) + np.where(lx > LOGX[-1], hi * (lx - LOGX[-1]), 0)
        return np.exp(out)


_tab_g, _tab_e, _tab_b = _Table(_TG, GAMMA_GRID), _Table(_TE, ALPHA_GRID), _Table(_TB, None)


# ---------------------------------------------------------------- models
class Model:
    """params = (rho_s, r_s[, shape]); x = r / r_s. Subclasses give rho_t, mt (M/(4 pi rho_s r_s^3)), k, sigma_t."""
    name = ''
    shape_range = None

    @classmethod
    def _shape(cls, p): return p[2] if len(p) > 2 else None
    @classmethod
    def rho(cls, r, p): return p[0] * cls.rho_t(np.asarray(r, float) / p[1], cls._shape(p))
    @classmethod
    def mass3d(cls, r, p): return 4 * np.pi * p[0] * p[1] ** 3 * cls.mt(np.asarray(r, float) / p[1], cls._shape(p))
    @classmethod
    def sigma(cls, R, p): return p[0] * p[1] * cls.sigma_t(np.asarray(R, float) / p[1], cls._shape(p))


class NFW(Model):
    name = 'nfw'
    @staticmethod
    def rho_t(x, s=None): return nfw_rho(x)
    @staticmethod
    def mt(x, s=None): return np.log1p(x) - x / (1 + x)
    @staticmethod
    def k(s=None): return 1.0
    @staticmethod
    def sigma_t(X, s=None):
        X = np.asarray(X, float)
        out = np.empty_like(X)
        near = np.abs(X - 1) < 1e-6
        lo, hi = (X < 1) & ~near, (X > 1) & ~near
        a = X[lo]
        out[lo] = 2 * (1 - 2 / np.sqrt(1 - a * a) * np.arctanh(np.sqrt((1 - a) / (1 + a)))) / (a * a - 1)
        a = X[hi]
        out[hi] = 2 * (1 - 2 / np.sqrt(a * a - 1) * np.arctan(np.sqrt((a - 1) / (a + 1)))) / (a * a - 1)
        out[near] = 2 / 3
        return out


class GNFW(Model):
    name = 'gnfw'
    shape_range = (0.0, 2.0)
    rho_t = staticmethod(gnfw_rho)
    @staticmethod
    def mt(x, g): return x ** (3 - g) / (3 - g) * special.hyp2f1(3 - g, 3 - g, 4 - g, -x)
    @staticmethod
    def k(g): return 2 - g
    @staticmethod
    def sigma_t(X, g): return _tab_g(X, g)


class Beta(Model):
    name = 'beta'
    shape_range = (0.4, 2.0)
    rho_t = staticmethod(beta_rho)
    @staticmethod
    def mt(x, b):
        b = np.where(np.abs(np.asarray(b) - 1) < 1e-9, 1.0, b)[()]      # hyp2f1 fails for r/r_c > 20 at b = 1 - 1e-16 (grid node), not at exactly 1
        return x ** 3 / 3 * special.hyp2f1(1.5, 1.5 * b, 2.5, -x * x)
    @staticmethod
    def k(b): return np.sqrt(2 / (3 * b - 2)) if b > 2 / 3 else np.nan
    @staticmethod
    def sigma_t(X, b):
        return np.sqrt(np.pi) * special.gamma(1.5 * b - .5) / special.gamma(1.5 * b) * (1 + X * X) ** ((1 - 3 * b) / 2)


class Einasto(Model):
    name = 'einasto'
    shape_range = (0.05, 0.6)
    rho_t = staticmethod(ein_rho)
    @staticmethod
    def mt(x, a):
        s = 3 / a
        # e^{2/a} a^-1 (a/2)^{3/a} Gamma(3/a) * P(3/a, (2/a) x^a)
        pref = np.exp(2 / a + s * np.log(a / 2) + special.gammaln(s)) / a
        return pref * special.gammainc(s, (2 / a) * x ** a)
    @staticmethod
    def k(a): return 1.0
    @staticmethod
    def sigma_t(X, a): return _tab_e(X, a)


class Burkert(Model):
    name = 'burkert'
    rho_t = staticmethod(burk_rho)
    @staticmethod
    def mt(x, s=None): return 0.25 * (np.log1p(x * x) + 2 * np.log1p(x) - 2 * np.arctan(x))
    _K = optimize.brentq(lambda x: x / (1 + x) + 2 * x * x / (1 + x * x) - 2, 0.1, 5, xtol=1e-14)
    @classmethod
    def k(cls, s=None): return cls._K
    @staticmethod
    def sigma_t(X, s=None): return _tab_b(X)


MODELS = {m.name: m for m in (NFW, GNFW, Beta, Einasto, Burkert)}


# ---------------------------------------------------------------- derived quantities
def rho_crit(z):
    return float(config.COSMO.critical_density(z).to(u.Msun / u.Mpc ** 3).value)


def derive(model, p, z):
    """r200, M200 (200 rho_c(z)), r_m2, c_m2 = r200/r_m2, rho_at_rm2."""
    target = np.log(200 * rho_crit(z))
    f = lambda lr: np.log(3 * model.mass3d(np.exp(lr), p) / (4 * np.pi * np.exp(3 * lr))) - target
    lo, hi = np.log(1e-4 * p[1]), np.log(1e3 * p[1])
    if f(lo) * f(hi) > 0:
        r200 = np.nan
    else:
        r200 = np.exp(optimize.brentq(f, lo, hi, xtol=1e-12, rtol=1e-12))
    s = model._shape(p)
    rm2 = model.k(s) * p[1]
    return dict(r200=r200, M200=float(model.mass3d(r200, p)) if np.isfinite(r200) else np.nan,
                r_m2=rm2, c_m2=r200 / rm2, rho_at_rm2=float(model.rho(rm2, p)) if np.isfinite(rm2) else np.nan)


def from_M200_c(model, logM200, c_m2, shape, z):
    """Native params (rho_s, r_s[, shape]) with given M200 and c_m2 (closed form, no root finding)."""
    d200 = 200 * rho_crit(z)
    r200 = (3 * 10 ** logM200 / (4 * np.pi * d200)) ** (1 / 3)
    x200 = c_m2 * model.k(shape)
    rs = r200 / x200
    rho_s = d200 * x200 ** 3 / (3 * model.mt(x200, shape))
    return (rho_s, rs) if shape is None else (rho_s, rs, shape)
