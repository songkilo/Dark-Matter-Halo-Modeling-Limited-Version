"""Hierarchical WL + multi-radius SL fit of SIDM (global sigma/m) on the cubes built by sidm_pre.py; same likelihood cubes / PSIS-LOO as wlsl_multi.
HS: params muM, sM, a, sig (c-M population; a,sig pinned for prior='d19'), ls = log10 sigma/m (5 Gyr, flat in log), optional per-cluster age scaling."""
import sys, os, json, pathlib, warnings; HERE = pathlib.Path(__file__).parent; sys.path.insert(0, str(HERE))
for p in (HERE.parents[0] / 'wlsl', HERE.parents[0] / 'wlsl_multi'): sys.path.insert(0, str(p))
warnings.filterwarnings('ignore')
import numpy as np, lib, mf, bcg2
import multi_fit as MF
from scipy.special import logsumexp
import sidm_pre as SP
GM = mf.GM; GSS = SP.GS_SIDM; OUTD = lib.ROOT / 'outputs/analysis/sidm'
MF.FLOOR, MF.RHO = float(os.environ.get('SL_FLOOR', 0.10)), 0.8   # SL_FLOOR env: robustness runs (default 0.10 = baseline)
LS_LO, LS_HI = -2.0, np.log10(5.0)

class SData(MF.Data):
    """Data + the 'sidm' model (variant name nm, e.g. 'sidm' | 'sidm_nobar' | 'sidm_salp')"""
    def __init__(self, nm='sidm'):
        super().__init__(['nfw']); self.nm = nm
        self.Dm[nm] = [lib.load(n, nm) for n in self.names]; self.Lwl[nm] = np.array([MF.wl_scaled(self.Dm[nm][i], self.names[i]) for i in range(self.N)])
        self.TB[nm] = [np.load(lib.CACHE / f'{mf.F(n)}__{nm}__b{lib.SLC}.npz')['TH'] for n in self.names]
        self.TM[nm] = {n: np.load(MF.CAC / f'{mf.F(n)}__{nm}__m.npz')['TH'] for n in self.names if n in MF.BYNAME and (MF.CAC / f'{mf.F(n)}__{nm}__m.npz').exists()}

def age_shift(z, mode, t0=5.0):
    """per-cluster log10(t_i/5Gyr). mode: float t (Gyr) constant | 'z': t = age(z) - age(z_form=3)... (cosmic age minus formation epoch, capped >=1 Gyr)"""
    if isinstance(mode, (int, float)): return np.full(len(z), np.log10(mode / t0))
    from astropy.cosmology import Planck18 as C
    t = np.array([C.age(x).value - C.age(3.0).value for x in z]); return np.log10(np.maximum(t, 1.0) / t0)

class HS:
    def __init__(self, z, L, dlt=None, prior='free', sf=0.16, trend=False):
        self.model = 'sidm'; self.z = np.asarray(z); self.N = len(z); self.gy = mf.GY['c']; self.dM, self.dy = GM[1] - GM[0], self.gy[1] - self.gy[0]; self.prior = prior; self.sf = sf
        mx = L.reshape(self.N, -1).max(1); self.mx = mx; self.logE = np.maximum(L - mx[:, None, None, None], -700.0)
        self.dlt = np.zeros(self.N) if dlt is None else np.asarray(dlt)
        sp = [('muM', 13.8, 15.6), ('sM', 0.05, 1.0), ('a', self.gy[0] + 0.15, self.gy[-1] - 0.15), ('sig', 0.04, 0.8), ('ls', LS_LO, LS_HI)]
        if prior == 'd19':
            sp[2] = ('a', 0.5, 0.5001); sp[3] = ('sig', 0.1, 0.1001)
            import cmprior as CM; self.lc = np.array([CM.logc_d19(x) for x in z]); self.wyfix = mf.pop_w(self.gy[None, None], self.lc[..., None], sf)
        self.names = [s[0] for s in sp]; self.lo = np.array([s[1] for s in sp]); self.hi = np.array([s[2] for s in sp]); self.k = len(sp); self.gss = np.linspace(GSS[0], GSS[-1], L.shape[-1]); self.dg = self.gss[1] - self.gss[0]      # node grid of L (16 nodes, or finer: core_lib.fine)
    def _d(self, th): return dict(zip(self.names, th))
    def Es(self, ls):
        s = np.clip(ls + self.dlt, self.gss[0], self.gss[-1] - 1e-9); t = (s - self.gss[0]) / self.dg; k = np.floor(t).astype(int); f = t - k
        le = np.stack([(1 - f[n]) * self.logE[n][..., k[n]] + f[n] * self.logE[n][..., k[n] + 1] for n in range(self.N)]); return np.exp(le)
    def per_cluster(self, th):
        d = self._d(th); wM = mf.pop_w(GM, d['muM'], d['sM']); E = self.Es(d['ls'])
        if self.prior == 'd19': wy = self.wyfix
        else: wy = mf.pop_w(self.gy[None, None], d['a'], d['sig']) * np.ones((self.N, len(GM), 1))
        v = np.einsum('nmy,nmy->nm', E, wy); return np.log(np.maximum(v @ wM, 1e-300)) + self.mx
    def lp(self, th):
        if np.any(th < self.lo) or np.any(th > self.hi): return -np.inf
        d = self._d(th); pr = -0.5 * ((d['muM'] - 14.9) / 0.5) ** 2 - 0.5 * (d['sM'] / 0.5) ** 2 - 0.5 * (d['sig'] / 0.3) ** 2
        l = self.per_cluster(th).sum(); return float(l + pr) if np.isfinite(l) else -np.inf

def make_L(Dt, im=0, **kw):
    return Dt.C(Dt.nm, im, **kw)
def fit(h, seed, nw=32, nsteps=3000, burn=1000):
    ch, lp, tau = mf.run_emcee(h, seed, nw=nw, nsteps=nsteps, burn=burn); return ch, tau
def summ(flat, names, ls_idx=None, w=None):
    ls = flat[:, names.index('ls')]; sm = 10 ** ls; q = lambda x, p: float(np.percentile(x, p))
    out = dict(ul95=q(sm, 95), ul68=q(sm, 68), med=q(sm, 50), p16=q(sm, 16), p84=q(sm, 84), ls_med=q(ls, 50))
    # linear-flat prior in sigma/m (reweight log-flat samples by sigma/m)
    wt = sm / sm.sum(); o = np.argsort(sm); cw = np.cumsum(wt[o]); out['ul95_linprior'] = float(sm[o][np.searchsorted(cw, 0.95)])
    return out
