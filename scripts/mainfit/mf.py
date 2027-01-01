"""Step F main fit: library. Per-cluster grid likelihood cubes (forward_total physics: DM + miscentring + colossus 2-halo + gas/star rank-1 cov,
Sigma_crit/source-z via sc_bar & fb, m and dz marginalised) + hierarchical population model (emcee) + PSIS-LOO.
DM_V2=1 (v2 g_t + covariance, components_v2, R_INNER_MIN applied by the gt jsons / Cluster assertion).
Parametrisation (as forward_total / power.py): (logM200_DM, y, shape): y = log10 c_m2 (nfw, gnfw, einasto, burkert) or log10 r_c [Mpc] (beta); shape = gamma / alpha / beta.
Population: logM ~ N(muM, sM); y | M,z ~ N(a + B*x + C*(logM-15), sig), x = log10(1+z) - XPIV; shape ~ N(s0, ss) (constant; trend of shape param not fitted).
Nuisances: m ~ N(0, SIGM) analytic; dz ~ N(0, SIGDZ) 5-pt Gauss-Hermite; fixed miscentring f_mis=FMIS, sigma_off=SIGOFF (Rayleigh); 2-halo bias tinker10 x1."""
import os
os.environ['DM_V2'] = '1'
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(v, '1')
import sys, re, json, time, zlib, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import logsumexp
ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / 'scripts', ROOT / 'scripts' / 'model', ROOT / 'scripts' / 'mocks_D'): sys.path.insert(0, str(p))
import config, forward_total as T, profiles as P
from shear_cat import sigcrit_inv
OUT = ROOT / 'outputs' / 'mainfit'
MODELS = ['nfw', 'gnfw', 'einasto', 'beta', 'burkert']
SIGM, SIGDZ, FMIS, SIGOFF = 0.055, 0.03, float(os.environ.get('MISC_FRAC', 0.25)), float(os.environ.get('MISC_SIG', 0.10))
MSUF = os.environ.get('MISC_TAG', '')      # miscentring sensitivity hook (MISC_SIG Mpc, MISC_FRAC, MISC_TAG e.g. _m20): separate caches/cubes, baseline untouched
GM = np.arange(13.6, 15.801, 0.1)
GY = {'c': np.arange(0.10, 1.401, 0.065), 'rc': np.arange(-1.6, 0.201, 0.09)}
GS = {'gnfw': np.arange(0.3, 1.801, 0.15), 'einasto': np.arange(0.08, 0.441, 0.04), 'beta': np.arange(0.7, 1.501, 0.1)}
YKIND = {'nfw': 'c', 'gnfw': 'c', 'einasto': 'c', 'burkert': 'c', 'beta': 'rc'}
MPIV = 15.0
GHX, GHW = np.polynomial.hermite_e.hermegauss(5); GHW = GHW / np.sqrt(2 * np.pi)
F = lambda n: re.sub(r'[^A-Za-z0-9+.\-_]', '_', n)


def thE_of(name):
    for r in pd.read_csv(ROOT / 'data/sl/theta_E.csv').itertuples():
        if config._norm(r.cluster) == config._norm(name) and 'not comparable' not in str(r.note): return (float(r.theta_E_arcsec), float(r.err), float(r.z_source))


def clean(cl):
    ok = np.isfinite(cl.R) & np.isfinite(cl.sc) & np.isfinite(cl.g) & np.isfinite(cl.ds_gas) & np.isfinite(cl.ds_star) & np.isfinite(np.diag(cl.cov))
    for a in ('R', 'sc', 'g', 'ds_gas', 'ds_star', 'Sb', 'eg', 'es'): setattr(cl, a, getattr(cl, a)[ok])
    cl.cov = cl.cov[np.ix_(ok, ok)]
    cl.C = cl.cov + np.outer(cl.eg, cl.eg) + np.outer(cl.es, cl.es); cl.Cinv = np.linalg.inv(cl.C); cl.logdet = np.linalg.slogdet(cl.C)[1]
    return cl


def sample_table():
    r = pd.read_csv(ROOT / 'outputs/dm_isolation/readiness_v2.csv'); w = pd.read_csv(ROOT / 'outputs/shapes/wl_all_summary_v2.csv')[['cluster', 'flags']]
    r = r[r.ready].merge(w, on='cluster', how='left'); r['flags'] = r['flags'].fillna('').astype(str)
    r['unflagged'] = r['flags'] == ''; r['sl'] = [thE_of(n) is not None for n in r.cluster]
    return r.reset_index(drop=True)


def resid_boost(j, emax=0.5):
    """residual (unapplied) member-dilution boost per bin from a *_gt_v2.json record; 1 where the boost is measured to worse than emax (e.g. Abell 2152: 2 sources in the reference annulus)."""
    b, a, e = (np.array(j[k], float) for k in ('boost', 'boost_applied', 'boost_err')); q = b / a
    return np.where(np.isfinite(q) & np.isfinite(e) & (e < emax), np.maximum(1.0, q), 1.0)


def _sens_adjust(cl, name):
    """Sensitivity tests only (env-driven; default = no change): MF_WL_SCALE=x multiplies g_t, its covariance and the baryon errors by x (C -> x^2 C);
    MF_BOOST_RES=1 applies the residual member-dilution boost B=max(1, boost/boost_applied) per bin from gt_v2.json where boost_err < 0.5 (g -> B g, C -> B C B)."""
    s = float(os.environ.get('MF_WL_SCALE', 1.0)); fac = np.full(len(cl.g), s)
    if os.environ.get('MF_BOOST_RES', '') == '1':
        j = json.load(open(ROOT / 'outputs/shapes' / f'{F(name)}_gt_v2.json'))
        if 'boost' in j and 'boost_applied' in j and len(j['boost']) == len(cl.g):
            fac = fac * resid_boost(j)
    if np.all(fac == 1.0): return cl
    cl.g = cl.g * fac; cl.cov = cl.cov * np.outer(fac, fac); cl.eg = cl.eg * fac; cl.es = cl.es * fac
    cl.C = cl.cov + np.outer(cl.eg, cl.eg) + np.outer(cl.es, cl.es); cl.Cinv = np.linalg.inv(cl.C); cl.logdet = np.linalg.slogdet(cl.C)[1]; return cl


def load_cluster(name):
    cl = clean(_sens_adjust(T.Cluster(F(name)), name)); cl.name = name; cl.thE = thE_of(name); return cl


def _theta_E(cl, Sm):
    Sb = T._mean_in(T.RG, Sm) + T._baryon_sigma_bar(cl)
    k = Sb * sigcrit_inv(cl.z, cl.thE[2])[0] - 1; j = np.nonzero(k >= 0)[0]
    if len(j) == 0: return 0.0
    j = j[-1]; RG = T.RG
    R = RG[j] if j == len(RG) - 1 else np.exp(np.interp(0, [k[j + 1], k[j]], np.log(RG[[j + 1, j]])))
    return float(R / T.d_ang(cl.z) * 206264.806)


def cube(cl, model, sigm=SIGM):
    """returns L [nM, ny, (ns)] WL log-lik (m, dz marginalised) and TE [nM,ny,(ns)] SL log-lik (or None)."""
    mod = P.MODELS[model]; yk = YKIND[model]; gy = GY[yk]; gs = GS.get(model, [None])
    d2, S2 = T._twohalo_unit(round(cl.z, 3)); lR = np.log(cl.R); lRG = np.log(T.RG)
    bias = {M: T._bias(10 ** M, cl.z) for M in GM}
    L = np.full((len(GM), len(gy), len(gs)), -np.inf); TE = np.zeros_like(L) if cl.thE else None
    base = cl.ds_gas + cl.ds_star; Ci = cl.Cinv; n = len(cl.R)
    const = -0.5 * (cl.logdet + n * np.log(2 * np.pi))
    scs = np.array([cl.sc * (1 + cl.dlnsc * SIGDZ * x) for x in GHX])               # [5, nb]
    for i, M in enumerate(GM):
        r200 = (3 * 10 ** M / (4 * np.pi * 200 * P.rho_crit(cl.z))) ** (1 / 3)
        for j, y in enumerate(gy):
            for k, s in enumerate(gs):
                c = 10 ** y if yk == 'c' else r200 / (10 ** y * mod.k(s))
                try:
                    p = P.from_M200_c(mod, M, c, s, cl.z); S = mod.sigma(T.RG, p)
                except Exception: continue
                if not np.all(np.isfinite(S)): continue
                Sm = T._miscentre(S, FMIS, SIGOFF); ds = T._mean_in(T.RG, Sm) - Sm
                ds = ds + bias[M] * d2; Sm = Sm + bias[M] * S2
                di = np.interp(lR, lRG, ds) + base; Si = np.interp(lR, lRG, Sm) + cl.Sb
                den = np.maximum(1 - cl.fb * scs * Si[None], 0.05); pr = scs * di[None] / den            # [5, nb] (m=0)
                r0 = cl.g[None] - pr; Cr = r0 @ Ci; Cp = pr @ Ci
                d0 = np.einsum('kb,kb->k', Cr, r0); bb = np.einsum('kb,kb->k', Cp, r0); A = np.einsum('kb,kb->k', Cp, pr) + 1 / sigm ** 2
                lk = -0.5 * d0 + bb ** 2 / (2 * A) - np.log(sigm * np.sqrt(A)) + const
                L[i, j, k] = logsumexp(lk, b=GHW)
                if cl.thE: TE[i, j, k] = -0.5 * ((_theta_E(cl, Sm) - cl.thE[0]) / cl.thE[1]) ** 2
    L = np.nan_to_num(L, nan=-np.inf, neginf=-np.inf)
    return L, TE


def cluster_cubes(name, sigm=SIGM, models=MODELS):
    cl = load_cluster(name); out = {}
    for m in models: out[m] = cube(cl, m, sigm)
    return name, cl.z, out


def build_all(names, sigm, tag, jobs=int(os.environ.get('NJ', 19))):
    f = OUT / f'cubes_{tag}.npz'
    if f.exists():
        d = np.load(f, allow_pickle=True); return d['z'], d['cubes'].item()
    from joblib import Parallel, delayed
    t0 = time.time()
    res = Parallel(n_jobs=jobs)(delayed(cluster_cubes)(n, sigm) for n in names)
    z = np.array([r[1] for r in res]); cubes = {m: dict(L=np.array([r[2][m][0] for r in res]),
                                              TE=np.array([r[2][m][1] if r[2][m][1] is not None else np.zeros_like(r[2][m][0]) for r in res]),
                                              hasSL=np.array([r[2][m][1] is not None for r in res])) for m in MODELS}
    OUT.mkdir(exist_ok=True); np.savez_compressed(f, z=z, cubes=np.array(cubes, dtype=object), names=np.array(names))
    print(f'cubes {tag} {time.time() - t0:.0f}s', flush=True); return z, cubes


# ------------------------------------------------------------------ hierarchical model
def stacking(E, n_it=200000, tol=1e-12):
    """E [N, K] pointwise ELPD -> stacking weights (Yao+18): max sum_i log sum_k w_k exp(E_ik). The problem is concave, so the EM iteration reaches the global maximum
    (a single Nelder-Mead start can stop early); the bound max_k mean(P_ik / P_i.w) - 1 on the remaining gain is checked."""
    P = np.exp(E - E.max(1, keepdims=True)); w = np.full(P.shape[1], 1 / P.shape[1])
    for _ in range(n_it):
        g = (P / (P @ w)[:, None]).mean(0); v = w * g; d = abs(v - w).max(); w = v / v.sum()
        if d < tol: break
    gap = (P / (P @ w)[:, None]).mean(0).max() - 1; assert gap < 1e-4, f'stacking not converged: {gap:.1e}'
    return w


def pop_w(x, mu, s):
    """weights of a Gaussian population truncated to the parameter grid, normalised to 1 over the grid (last axis). Trapezoid rule: the two edge nodes stand for half a cell."""
    e = -0.5 * ((x - mu) / s) ** 2; w = np.exp(e - e.max(-1, keepdims=True)); w[..., 0] *= 0.5; w[..., -1] *= 0.5; return w / w.sum(-1, keepdims=True)


def shape_mean(names, flat, model):
    """population mean of the shape parameter (mean of the Gaussian truncated to the grid; differs from its centre s0 when the scatter reaches a grid edge) for every row of flat [draws, k]"""
    x = GS[model]; a, s = (np.asarray(flat[:, names.index(n)], float)[:, None] for n in ('s0', 'ss')); return pop_w(x[None], a, s) @ x


class Hier:
    def __init__(self, model, z, L, trend=True):
        self.model, self.trend = model, trend; self.yk = YKIND[model]; self.gy = GY[self.yk]; self.gs = GS.get(model)
        self.N = len(z); self.x = np.log10(1 + z) - np.log10(1 + z).mean(); self.xm = float(np.log10(1 + z).mean())
        mx = L.reshape(self.N, -1).max(1); self.mx = mx
        self.E = np.exp(L - mx[:, None, None, None])
        self.dM, self.dy = GM[1] - GM[0], self.gy[1] - self.gy[0]; self.ds = (self.gs[1] - self.gs[0]) if self.gs is not None else 1.0
        sp = [('muM', 13.8, 15.6), ('sM', 0.05, 1.0), ('a', self.gy[0] + 0.15, self.gy[-1] - 0.15)]
        if trend: sp += [('B', -6, 6), ('C', -2, 2)]
        sp += [('sig', 0.04, 0.8)]
        if self.gs is not None: sp += [('s0', self.gs[0], self.gs[-1]), ('ss', self.ds, 0.6 * (self.gs[-1] - self.gs[0]))]
        self.names = [s[0] for s in sp]; self.lo = np.array([s[1] for s in sp]); self.hi = np.array([s[2] for s in sp]); self.k = len(sp)

    def _d(self, th): return dict(zip(self.names, th))

    def per_cluster(self, th):
        d = self._d(th); B, C = d.get('B', 0.0), d.get('C', 0.0)
        wM = pop_w(GM, d['muM'], d['sM'])                          # [nM]
        m = d['a'] + B * self.x[:, None] + C * (GM[None] - MPIV)                                                                  # [N,nM]
        wy = pop_w(self.gy[None, None], m[..., None], d['sig'])  # [N,nM,ny]
        if self.gs is not None:
            ws = pop_w(self.gs, d['s0'], d['ss'])
            E = self.E @ ws
        else: E = self.E[..., 0]
        v = np.einsum('nmy,nmy->nm', E, wy)
        return np.log(np.maximum(v @ wM, 1e-300)) + self.mx

    def lp(self, th):
        if np.any(th < self.lo) or np.any(th > self.hi): return -np.inf
        d = self._d(th); pr = -0.5 * ((d['muM'] - 14.9) / 0.5) ** 2 - 0.5 * (d['sM'] / 0.5) ** 2 - 0.5 * (d['sig'] / 0.3) ** 2
        if self.trend: pr += -0.5 * (d['B'] / 3) ** 2 - 0.5 * d['C'] ** 2
        if self.gs is not None: pr += -0.5 * (d['ss'] / (0.5 * (self.gs[-1] - self.gs[0]))) ** 2
        l = self.per_cluster(th).sum()
        return float(l + pr) if np.isfinite(l) else -np.inf


def sampler(h, nw, seed):
    """ensemble sampler used by every fit: differential evolution + stretch moves, seeded. (emcee 3.1.6 DESnookerMove does not sample the target distribution: tests/test_sampler.py)"""
    import emcee
    s = emcee.EnsembleSampler(nw, h.k, h.lp, moves=[(emcee.moves.DEMove(), 0.8), (emcee.moves.StretchMove(), 0.2)]); s.random_state = np.random.RandomState(seed).get_state(); return s


def run_emcee(h, seed, nw=40, nsteps=8000, burn=2500):
    import emcee
    rng = np.random.default_rng(seed)
    pri = rng.uniform(h.lo, h.hi, (1500, h.k)); lp = np.array([h.lp(t) for t in pri]); best = pri[np.argsort(lp)[-nw:]]
    p0 = np.clip(best + 0.02 * (h.hi - h.lo) * rng.standard_normal(best.shape), h.lo + 1e-6, h.hi - 1e-6)
    s = sampler(h, nw, seed); s.run_mcmc(p0, nsteps, progress=False)
    try: tau = s.get_autocorr_time(discard=burn, tol=0)
    except Exception: tau = np.full(h.k, np.nan)
    return s.get_chain(discard=burn), s.get_log_prob(discard=burn), tau          # [steps, nw, k]


def split_rhat_ess(ch):
    """ch: [chains, draws] -> (split R-hat, bulk ESS) via arviz."""
    import arviz as az
    d = az.from_dict({'posterior': {'x': ch}})
    return float(az.rhat(d)['x']), float(az.ess(d)['x'])


def convergence(chains, names, taus):
    """chains: list over independent ensembles of [steps, nw, k]. Walkers treated as chains (split-R-hat), ESS = min(arviz bulk, nw*steps/tau summed)."""
    rows = []
    for k, nm in enumerate(names):
        c = np.concatenate([a[:, :, k].T for a in chains], axis=0)            # [chains, steps]
        r, e = split_rhat_ess(c)
        tau_e = sum(a.shape[0] * a.shape[1] / t[k] for a, t in zip(chains, taus)) if np.all(np.isfinite([t[k] for t in taus])) else np.nan
        rows.append(dict(param=nm, rhat=r, ess_bulk=e, ess_tau=tau_e, median=float(np.median(c)), lo16=float(np.percentile(c, 16)), hi84=float(np.percentile(c, 84)),
                         lo2p5=float(np.percentile(c, 2.5)), hi97p5=float(np.percentile(c, 97.5))))
    return pd.DataFrame(rows)


def loo_pointwise(h, flat, ndraw=1000, seed=0):
    import arviz as az
    rng = np.random.default_rng(seed); th = flat[rng.choice(len(flat), ndraw, replace=False)]
    ll = np.array([h.per_cluster(t) for t in th])                                    # [draw, N]
    r = az.loo(az.from_dict({'posterior': {'x': np.zeros((1, ndraw))}, 'log_likelihood': {'g': ll[None]}}), pointwise=True)
    return np.asarray(r.elpd_i), np.asarray(r.pareto_k), float(r.p)


def cluster_posteriors(h, flat, ndraw=300, seed=1):
    """per-cluster posterior samples of (logM200, y, shape) conditional on random hyper draws; uniform jitter within the grid cell. -> [N, ndraw, 3]"""
    rng = np.random.default_rng(seed); th = flat[rng.choice(len(flat), ndraw, replace=False)]; N = h.N
    out = np.full((N, ndraw, 3), np.nan); ns = 1 if h.gs is None else len(h.gs); gs = h.gs if h.gs is not None else np.array([np.nan])
    for t_i, t in enumerate(th):
        d = h._d(t); B, C = d.get('B', 0.0), d.get('C', 0.0)
        wM = pop_w(GM, d['muM'], d['sM'])
        m = d['a'] + B * h.x[:, None] + C * (GM[None] - MPIV)
        wy = pop_w(h.gy[None, None], m[..., None], d['sig'])
        ws = pop_w(gs, d['s0'], d['ss']) if h.gs is not None else np.ones(1)
        W = h.E * (wM[None, :, None, None] * wy[..., None] * ws[None, None, None])
        W = W.reshape(N, -1); cs = np.cumsum(W, 1); cs /= cs[:, -1:]
        idx = (cs < rng.random((N, 1))).sum(1); idx = np.minimum(idx, W.shape[1] - 1)
        iM, iy, is_ = np.unravel_index(idx, (len(GM), len(h.gy), ns))
        jit = lambda i, n: np.where(i == 0, 0.5 * (u := rng.random(N)), np.where(i == n - 1, -0.5 * u, u - 0.5))      # edge nodes stand for the inner half cell
        out[:, t_i, 0] = GM[iM] + jit(iM, len(GM)) * h.dM; out[:, t_i, 1] = h.gy[iy] + jit(iy, len(h.gy)) * h.dy
        if h.gs is not None: out[:, t_i, 2] = gs[is_] + jit(is_, ns) * h.ds
    return out, th


def fit_job(args):
    """one independent ensemble: (tag, model, trend, seed) -> chains. cubes loaded from disk."""
    tag, model, trend, seed, subset, use_sl, cubetag = args
    z, cubes = build_all(None, None, cubetag)
    z = np.asarray(z); L = cubes[model]['L'].copy()
    if use_sl: L = L + np.where(cubes[model]['hasSL'][:, None, None, None], cubes[model]['TE'], 0.0)
    sel = np.asarray(subset); h = Hier(model, z[sel], L[sel], trend)
    ch, lp, tau = run_emcee(h, seed); return args, ch, tau
