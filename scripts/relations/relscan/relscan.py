"""Calibrated relation scan: per-cluster posteriors (5 DM models) on MOCK shear + hierarchical EIV bivariate-Gaussian estimator vs naive Pearson.
MOCKS ONLY (no real shear is fitted; real v2 noise/baryon components, lit masses, and the empirical X-ray gas table are used as templates).
python scripts/relations/relscan/relscan.py cubes | null | inject | report | selftest [--n 80 --jobs 12]
Variables (per cluster, samples (N,K)): per model m: m.rs m.rho0 [m.shape] m.M m.c ; z=log10(1+z); rc beta n0 Mgas fgas (X-ray, drawn indep. from the real table) ; Mstar.
Estimator: pop = bivariate Gaussian (mx,my,sx,sy,rho); cluster likelihood = mean_k N2(theta_k)/pi_int(theta_k) over posterior samples (pi_int = interim prior density
 of the grid posterior, 2D histogram-KDE); MLE; LRT for rho=0 and rho=rho_ref. rho_ref = correlation of the NOISE-FREE parameters (continuous ML of each model to the
 truth shear, or truth values) -> deviation from it is fit-induced. Naive = Pearson of MAP point estimates (obs gas).  Outputs outputs/ideas/relscan/*.csv"""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(v, '1')
import sys, zlib, argparse, warnings, itertools, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy import optimize, stats
from scipy.special import logsumexp
from scipy.ndimage import gaussian_filter
ROOT = Path(__file__).resolve().parents[3]
for p in ('', 'scripts', 'scripts/model', 'scripts/mocks_D', 'scripts/relations'): sys.path.insert(0, str(ROOT / p))
import config, power_tests as PI, forward_total as T
P = T.P
OUT = ROOT / 'outputs' / 'ideas' / 'relscan'; OUT.mkdir(parents=True, exist_ok=True); MODE = os.environ.get('RELSCAN_MODE', 'cluster')   # cluster (literature/Duffy-centred priors) | common (broad flat identical priors) | learned (Gaussian population prior fitted per mock)
CUBE = OUT / ('cubes.npz' if MODE == 'cluster' else 'cubes_common.npz')
MODELS = ['nfw', 'gnfw', 'beta', 'einasto', 'burkert']
DMG = np.linspace(-0.72, 0.72, 13); DCG = np.linspace(-0.6, 0.6, 25)
SHG = {'nfw': [None], 'burkert': [None], 'gnfw': np.arange(0.0, 1.401, 0.2), 'beta': np.arange(0.7, 1.501, 0.1), 'einasto': np.arange(0.08, 0.441, 0.04)}
SHT = {'gnfw': (0.7, 0.25), 'beta': (1.1, 0.15), 'einasto': (0.2, 0.04)}      # truth shape mean, sd (injection scenarios / beta-truth null uses sd=0)
LWM = -0.5 * (DMG / 0.3) ** 2; LWM -= logsumexp(LWM)
K = int(os.environ.get('RELSCAN_K', 80))  # posterior samples per cluster (systematic resampling of the grid posterior)
ABSM = np.arange(14.0, 15.801, 0.1); ABSC = np.arange(0.1, 1.301, 0.05)   # common absolute grids (MODE != cluster)
OTHER = ['z', 'rc', 'beta', 'n0', 'Mgas', 'Mstar']       # fgas dropped (ratio sharing M200 denominator; not modelled jointly)
SC_C, SC_M = 0.1, 0.15


def dm_vars(m): return [f'{m}.rs', f'{m}.rho0'] + ([f'{m}.shape'] if m in SHT else []) + [f'{m}.M', f'{m}.c']
def all_pairs():
    out = []
    for m in MODELS: out += list(itertools.combinations(dm_vars(m), 2)) + [(v, o) for v in dm_vars(m) for o in OTHER]
    return out + list(itertools.combinations(OTHER, 2))


def duffy(lM, z): return np.log10(5.71 * (10 ** lM * config.COSMO.h / 2e12) ** -0.084 * (1 + z) ** -0.47)


# ------------------------------------------------------------------ cubes
def build(cl, m):
    lM = cl.lit + DMG if MODE == 'cluster' else ABSM; lc = cl.lcD + DCG if MODE == 'cluster' else ABSC; shs = SHG[m]; mod = P.MODELS[m]; nb = len(cl.R)
    Pr = np.zeros((len(lM), len(lc), len(shs), nb)); NV = {k: np.zeros(Pr.shape[:3]) for k in ('rs', 'rho0', 'shape', 'M', 'c')}
    d200 = 200 * P.rho_crit(cl.z)
    for i, M in enumerate(lM):
        r200 = (3 * 10 ** M / (4 * np.pi * d200)) ** (1 / 3)
        for j, c in enumerate(lc):
            for k, s in enumerate(shs):
                Pr[i, j, k] = PI.pr(cl, M, 10 ** c, s, m); x = 10 ** c * mod.k(s)
                NV['rs'][i, j, k] = np.log10(r200 / x); NV['rho0'][i, j, k] = np.log10(d200 * x ** 3 / (3 * mod.mt(x, s)))
                NV['shape'][i, j, k] = np.nan if s is None else s; NV['M'][i, j, k] = M; NV['c'][i, j, k] = c
    return Pr, NV


def _bj(a): return build(*a)


def get_cubes(cls, jobs):
    meta = [(c.name, len(c.R)) for c in cls]
    if CUBE.exists():
        d = np.load(CUBE, allow_pickle=True); cub = d['cubes'].item()
        if cub.get('__meta__') == meta: return cub          # stale-cache guard (templates change when v2 rollout updates)
    from joblib import Parallel, delayed
    keys = [(t, m) for t in range(len(cls)) for m in MODELS]
    res = Parallel(n_jobs=jobs)(delayed(_bj)((cls[t], m)) for t, m in keys)
    cub = dict(zip(keys, res)); cub['__meta__'] = meta; np.savez_compressed(CUBE, cubes=np.array(cub, dtype=object)); return cub


# ------------------------------------------------------------------ globals / gas
_G = {}
def init(jobs=1):
    if not _G:
        warnings.filterwarnings('ignore'); cls = PI.load_clusters(); _G['cls'] = cls; _G['cub'] = get_cubes(cls, jobs); PI._G['cls'] = cls
        g = pd.read_csv(ROOT / 'outputs/xray/gas_fits.csv'); g = g[(g.core_excised == 0) & (g.rc_kpc > 0) & (g.rc_kpc_err > 0) & (g.beta_err > 0) & (g.n_e0_err > 0) & (g.n_e0 > 0)]
        _G['gas'] = g[['rc_kpc', 'rc_kpc_err', 'beta', 'beta_err', 'n_e0', 'n_e0_err']].to_numpy(float)
        _G['Mstar'] = np.array([np.log10(c.fstar) + c.lit for c in cls]); _G['pi'] = {}; _G['tok'] = None
    return _G['cls'], _G['cub']


def mgas(rc_kpc, beta, n0):
    """log10 Mgas(<1 Mpc) [Msun] of a beta model (arrays)."""
    rc_kpc, beta, n0 = np.broadcast_arrays(*(np.asarray(a, float) for a in (rc_kpc, beta, n0)))
    X = 1000.0 / rc_kpc; u = np.linspace(0, 1, 201); x = X[..., None] * u; f = x ** 2 * (1 + x ** 2) ** (-1.5 * beta[..., None])
    I = np.trapezoid(f, x, axis=-1); rc_cm = rc_kpc * 3.0857e21
    return np.log10(4 * np.pi * 1.17 * 1.6726e-24 * n0 * rc_cm ** 3 * I / 1.989e33)


def gas_obs(row, rng, size=None):
    rc, erc, b, eb, n0, en0 = row
    f = lambda v, e, ln: (v * np.exp(min(e / v, 0.8) * rng.standard_normal(size)) if ln else np.clip(v + min(e, 0.3) * rng.standard_normal(size), 0.4, 2.5))
    return f(rc, erc, True), f(b, eb, False), f(n0, en0, True)


# ------------------------------------------------------------------ hierarchical estimator
def hfit(x, y, lp, fix_r=None, st=None):
    """x,y,lp (N,K). MLE of bivariate Gaussian pop with importance weights 1/pi (lp = log pi). Returns dict(ll,mx,my,sx,sy,r)."""
    px, py = x.mean(1), y.mean(1); sx0, sy0 = max(x.std(), 1e-6), max(y.std(), 1e-6); lo = np.log([0.03 * max(px.std(), 1e-6), 0.03 * max(py.std(), 1e-6)])
    def nll(t):
        mx, my, lsx, lsy = t[:4]; r = np.tanh(t[4]) if fix_r is None else fix_r; sx, sy = np.exp(lsx), np.exp(lsy)
        a, b = (x - mx) / sx, (y - my) / sy; q = (a * a - 2 * r * a * b + b * b) / (1 - r * r)
        l = -0.5 * q - np.log(2 * np.pi * sx * sy * np.sqrt(1 - r * r)) - lp
        return -(logsumexp(l, axis=1) - np.log(l.shape[1])).sum()
    nr = 5 if fix_r is None else 4
    bd = [(None, None)] * 2 + [(lo[0], lo[0] + 8), (lo[1], lo[1] + 8)] + ([(-2.5, 2.5)] if fix_r is None else [])
    starts = [[px.mean(), py.mean(), np.log(0.7 * px.std() + 1e-6), np.log(0.7 * py.std() + 1e-6)], [px.mean(), py.mean(), np.log(sx0), np.log(sy0)]]
    if st is not None: starts.append(list(st[:4]))
    starts = [s_ + ([0.0] if nr == 5 else []) for s_ in starts]
    if nr == 5 and st is not None and len(st) == 5: starts.append(list(st))
    best = None
    for s_ in starts:
        s_ = [min(max(v, b[0]) if b[0] is not None else v, b[1]) if b[1] is not None else v for v, b in zip(s_, bd)]
        res = optimize.minimize(nll, s_, method='L-BFGS-B', bounds=bd)
        if best is None or res.fun < best.fun: best = res
    t = list(best.x); r = np.tanh(t[4]) if fix_r is None else fix_r
    return dict(ll=-best.fun, mx=t[0], my=t[1], sx=np.exp(t[2]), sy=np.exp(t[3]), r=r, x=best.x)


def naive(px, py):
    r, p = stats.pearsonr(px, py); return r, p, r * py.std() / px.std()


def hier(x, y, lp, rref):
    f0 = hfit(x, y, lp, fix_r=0.0); f = hfit(x, y, lp, st=list(f0['x'][:4]) + [0.0]); out = dict(hr=f['r'], ll=f['ll'], ll0=f0['ll'], hslope=f['r'] * f['sy'] / f['sx'], hsx=f['sx'], hsy=f['sy'])
    out['llref'] = hfit(x, y, lp, fix_r=float(np.clip(rref, -0.97, 0.97)), st=f['x'][:4])['ll'] if np.isfinite(rref) else np.nan
    out['ll'] = max(out['ll'], out['ll0'], out['llref'] if np.isfinite(out['llref']) else -np.inf)
    return out


# ------------------------------------------------------------------ interim prior tables
def derived(m, z, M, c, sh):
    """log10 rs, log10 rho0 for arrays (continuous samples)."""
    mod = P.MODELS[m]; d200 = 200 * P.rho_crit(z); r200 = (3 * 10 ** M / (4 * np.pi * d200)) ** (1 / 3)
    k = np.sqrt(2 / (3 * sh - 2)) if m == 'beta' else (mod.k(sh) if m == 'gnfw' else mod.k(None)); x = 10 ** c * k
    return np.log10(r200 / x), np.log10(d200 * x ** 3 / (3 * mod.mt(x, sh if m in SHT else None)))


def jitter(m, z, ii, rng, NV, nsig=None):
    """continuous samples around grid nodes ii (any shape): uniform +- half cell in M, log c, shape; returns dict M,c,shape,rs,rho0."""
    dM, dc = 0.1, 0.05; Mn = NV['M'].ravel()[ii] + dM * (rng.random(ii.shape) - 0.5); cn = NV['c'].ravel()[ii] + dc * (rng.random(ii.shape) - 0.5); out = {'M': Mn, 'c': cn}
    if m in SHT:
        g = SHG[m]; st = g[1] - g[0]; sn = NV['shape'].ravel()[ii] + st * (rng.random(ii.shape) - 0.5); sn = np.clip(sn, max(g[0] - st / 2, 0.68) if m == 'beta' else g[0] - st / 2, g[-1] + st / 2); out['shape'] = sn
    else: sn = None
    out['rs'], out['rho0'] = derived(m, z, Mn, cn, sn); return out


def lnN_pop(m, t, Xa, zs):
    """log density of the learned Gaussian population prior at coordinates Xa=(logM, logc[, shape]); means carry a linear trend in zs=log10(1+z)-0.15 for logM and log c."""
    d = len(Xa); mu0 = t[:d]; bz = t[d:d + 2]; sd = np.exp(t[d + 2:2 * d + 2]); r = np.tanh(t[2 * d + 2])
    a = (Xa[0] - mu0[0] - bz[0] * zs) / sd[0]; b = (Xa[1] - mu0[1] - bz[1] * zs) / sd[1]
    q = (a * a - 2 * r * a * b + b * b) / (1 - r * r); l = -0.5 * q - np.log(2 * np.pi * sd[0] * sd[1] * np.sqrt(1 - r * r))
    if d == 3: l = l - 0.5 * ((Xa[2] - mu0[2]) / sd[2]) ** 2 - np.log(np.sqrt(2 * np.pi) * sd[2])
    return l


def _Xfull(m):
    NV = _G['cub'][(0, m)][1]; X = [NV['M'].ravel(), NV['c'].ravel()] + ([NV['shape'].ravel()] if m in SHT else []); return np.array([np.where(np.isfinite(a), a, 0.0) for a in X])


def lw_of(m, z): return lnN_pop(m, _G['lwpar'][m], _Xfull(m), np.log10(1 + z) - 0.15)


def prior_w(m, shape, t=None):
    """prior weight per node (flattened): cluster = N(lit,.3) in M; common = flat; learned = fitted population Gaussian with z-trend (per mock, per model)."""
    if MODE == 'cluster': return np.broadcast_to(np.exp(LWM)[:, None, None], shape).ravel()
    if MODE == 'common': return np.ones(int(np.prod(shape)))
    return np.exp(lw_of(m, _G['cls'][t].z))


def fit_pop(m, LLs, zs):
    """Learned prior: Gaussian pop in (logM, log c)[+ shape], means linear in z for M and c, ML from flat-prior grid posteriors (top-300 nodes/cluster)."""
    X = _Xfull(m); d = len(X); ws, nd = [], []
    for ll in LLs:
        o = np.argsort(ll)[-300:]; w = np.exp(ll[o] - ll[o].max()); ws.append(w / w.sum()); nd.append(o)
    ws = np.array(ws); nd = np.array(nd); Xs = X[:, nd]; zz = zs[:, None]
    sd_lo = np.array([0.05, 0.03] + ([0.5 * (SHG[m][1] - SHG[m][0])] if d == 3 else []))
    f = lambda t: -np.log(np.maximum((ws * np.exp(lnN_pop(m, t, Xs, zz))).sum(1), 1e-300)).sum()
    t0 = np.r_[[(ws * Xs[k]).sum() / len(ws) for k in range(d)], 0.0, 0.0, np.log([max(0.3, sd_lo[0]), max(0.15, sd_lo[1])] + ([max(0.3, sd_lo[2])] if d == 3 else [])), 0.0]
    bd = [(None, None)] * d + [(-5, 5)] * 2 + [(np.log(v), np.log(v) + 4) for v in sd_lo] + [(-2.5, 2.5)]
    return optimize.minimize(f, t0, method='L-BFGS-B', bounds=bd).x


def pi_tab(t, m, names):
    """per template/model interim-prior density table (smoothed histogram of prior samples) for 1D/2D combination; cached. Evaluate with pi_at()."""
    key = (t, m, names, _G.get('tok'))
    if key not in _G['pi']:
        NV = _G['cub'][(t, m)][1]; w = prior_w(m, NV['M'].shape, t)
        if MODE == 'cluster': vv = {n: NV[n].ravel() for n in ('rs', 'rho0', 'shape', 'M', 'c')}; wh = w
        else:
            rg_ = np.random.default_rng(1234); ww = np.where(np.isfinite(NV['rho0'].ravel()), w, 0.0); ww = ww / ww.sum(); ns_ = 60000
            ii_ = np.minimum(np.searchsorted(np.cumsum(ww), (np.arange(ns_) + rg_.random()) / ns_), len(ww) - 1); vv = jitter(m, _G['cls'][t].z, ii_, rg_, NV); wh = np.ones(ns_)
        v = [vv[n.split('.')[1]].ravel() for n in names]; v = [np.where(np.isfinite(a), a, np.nanmedian(a)) for a in v]; nb = 50 if len(v) == 1 else 40
        rg = [(np.nanmin(a) - 1e-9, np.nanmax(a) + 1e-9) for a in v]
        H, ed = np.histogramdd(np.array(v).T, bins=nb, range=rg, weights=wh)
        H = gaussian_filter(H, 1.0); _G['pi'][key] = (np.log(np.maximum(H, H.max() * 1e-8)), ed, nb)
    return _G['pi'][key]


def pi_at(tab, vals):
    H, ed, nb = tab; return H[tuple(np.clip(np.digitize(a, e) - 1, 0, nb - 1) for a, e in zip(vals, ed))]


# ------------------------------------------------------------------ mocks
def noiseless_ref(cl, truth_g, m, M0, lc0, s0):
    mod_sh = SHG[m]; sh = m in SHT
    def f(p):
        M, lc = p[0], p[1]; s = p[2] if sh else None
        r = truth_g - PI.pr(cl, M, 10 ** lc, s, m); return 0.5 * r @ cl.Cinv @ r
    bd = [(cl.lit - 0.9, cl.lit + 0.9), (cl.lcD - 0.7, cl.lcD + 0.7)] + ([(mod_sh[0], mod_sh[-1])] if sh else [])
    x0 = [M0, lc0] + ([float(np.clip(s0 if s0 is not None else np.mean(mod_sh), mod_sh[0], mod_sh[-1]))] if sh else [])
    r = optimize.minimize(f, x0, method='L-BFGS-B', bounds=bd, options=dict(maxiter=40, ftol=1e-7))
    M, lc = r.x[:2]; s = r.x[2] if sh else None; mod = P.MODELS[m]; d200 = 200 * P.rho_crit(cl.z); r200 = (3 * 10 ** M / (4 * np.pi * d200)) ** (1 / 3); x = 10 ** lc * mod.k(s)
    d = {'rs': np.log10(r200 / x), 'rho0': np.log10(d200 * x ** 3 / (3 * mod.mt(x, s))), 'M': M, 'c': lc}
    if sh: d['shape'] = s
    return d


def run_mock(spec, seed, pairs=None, ref=True):
    """spec: dict(truth='nfw'|gnfw|beta|einasto, inj=None | ('M'|'c'|'shape', Y, rho) | ('B', B) | ('XX', A, B, rho)). -> list of row dicts."""
    cls, cub = init(); PI._G['cls'] = cls
    if MODE == 'learned': _G['pi'] = {}
    rng = np.random.default_rng(zlib.crc32(f'{spec}{seed}'.encode())); N = 54
    idx = PI.sample_idx(len(cls), N, rng); cl_ = [cls[i] for i in idx]; truth = spec.get('truth', 'nfw'); inj = spec.get('inj')
    z = np.array([c.z for c in cl_]); lit = np.array([c.lit for c in cl_]); zv = np.log10(1 + z)
    grow = _G['gas'][rng.integers(0, len(_G['gas']), N)]; lMst = _G['Mstar'][rng.integers(0, len(cls), N)]
    def mk_tr():
        t = {'z': zv, 'rc': np.log10(grow[:, 0]), 'beta': grow[:, 2], 'n0': np.log10(grow[:, 4]), 'Mstar': lMst}
        t['Mgas'] = mgas(grow[:, 0], grow[:, 2], grow[:, 4]); t['fgas'] = t['Mgas'] - lit; return t
    tr = mk_tr()
    def std(v): return (v - v.mean()) / (v.std() + 1e-12)
    if inj and inj[0] == 'XX':                              # DM-free injection: B truth correlated with A (applied to the underlying gas row / M*)
        _, A, Bv, rho = inj; e = std(rng.standard_normal(N)); tgt = tr[Bv].mean() + tr[Bv].std() * (rho * std(tr[A]) + np.sqrt(1 - rho ** 2) * e)
        if Bv == 'Mstar': lMst = tgt
        elif Bv == 'rc': grow[:, 0] = 10 ** tgt
        elif Bv == 'n0': grow[:, 4] = 10 ** tgt
        elif Bv == 'beta': grow[:, 2] = np.clip(tgt, 0.4, 2.5)
        elif Bv == 'Mgas': grow[:, 4] = grow[:, 4] * 10 ** (tgt - tr['Mgas'])
        tr = mk_tr()
    ys = np.zeros(N); rho = 0.0; ivar = None
    if inj and inj[0] in ('M', 'c', 'shape'): ivar, Y, rho = inj; ys = std(tr[Y])
    mix = lambda e: rho * ys + np.sqrt(1 - rho ** 2) * std(e)
    M = lit + SC_M * (mix(rng.standard_normal(N)) if ivar == 'M' else rng.standard_normal(N))
    lc = duffy(M, z) + SC_C * (mix(rng.standard_normal(N)) if ivar == 'c' else rng.standard_normal(N))
    if inj and inj[0] == 'B': lc = lc - inj[1] * np.log10((1 + z) / 1.3)
    if truth != 'nfw':
        mu, sd = SHT[truth]; sd = sd if (truth != 'beta' or inj) and spec.get('shape_sd', True) else 0.0
        sh = mu + sd * (mix(rng.standard_normal(N)) if ivar == 'shape' else rng.standard_normal(N))
        sh = np.clip(sh, SHG[truth][0], SHG[truth][-1])
    else: sh = [None] * N
    gtrue = [PI.pr(c, M[i], 10 ** lc[i], sh[i], truth) for i, c in enumerate(cl_)]
    gobs = [gt + PI.noise(c, rng) for gt, c in zip(gtrue, cl_)]
    # gas / Mstar observations + posterior draws
    S, Pt, R = {}, {}, {}
    ob = [gas_obs(grow[i], rng) for i in range(N)]
    dr = [gas_obs(np.array([ob[i][0], grow[i][1], ob[i][1], grow[i][3], ob[i][2], grow[i][5]]), rng, K) for i in range(N)]
    S['z'] = np.repeat(zv[:, None], K, 1); Pt['z'] = zv; R['z'] = zv
    S['rc'] = np.array([np.log10(d[0]) for d in dr]); S['beta'] = np.array([d[1] for d in dr]); S['n0'] = np.array([np.log10(d[2]) for d in dr])
    S['Mgas'] = np.array([mgas(d[0], d[1], d[2]) for d in dr]); S['fgas'] = S['Mgas'] - lit[:, None]
    Pt['rc'] = np.log10([o[0] for o in ob]); Pt['beta'] = np.array([o[1] for o in ob]); Pt['n0'] = np.log10([o[2] for o in ob]); Pt['Mgas'] = mgas(*(10 ** Pt['rc'], Pt['beta'], 10 ** Pt['n0'])); Pt['fgas'] = Pt['Mgas'] - lit
    ob_st = lMst + 0.15 * rng.standard_normal(N); Pt['Mstar'] = ob_st; S['Mstar'] = ob_st[:, None] + 0.15 * rng.standard_normal((N, K))
    for v in ('rc', 'beta', 'n0', 'Mgas', 'fgas', 'Mstar'): R[v] = tr[v]
    # DM posteriors
    NODE = {}
    need = None if pairs is None else {v for p in pairs for v in p}
    for m in MODELS:
        vs = dm_vars(m)
        if need is not None and not (set(vs) & need): continue
        ii = np.zeros((N, K), int); mp = np.zeros(N, int)
        LLs = []
        for i, c in enumerate(cl_):
            Pr = cub[(idx[i], m)][0]; d = gobs[i] - Pr; LLs.append(np.nan_to_num((-0.5 * np.einsum('...b,bc,...c->...', d, c.Cinv, d)).ravel(), nan=-1e30))
        if MODE == 'learned': _G.setdefault('lwpar', {})[m] = fit_pop(m, LLs, np.log10(1 + z) - 0.15); _G['tok'] = (seed, str(spec))
        for i, c in enumerate(cl_):
            if MODE == 'cluster': pri = np.broadcast_to(LWM[:, None, None], cub[(idx[i], m)][1]['M'].shape).ravel()
            elif MODE == 'common': pri = 0.0
            else: pri = lw_of(m, cl_[i].z)
            ll = LLs[i] + pri; w = np.exp(ll - ll.max()); w /= w.sum(); ii[i] = np.minimum(np.searchsorted(np.cumsum(w), (np.arange(K) + rng.random()) / K), len(w) - 1); mp[i] = int(np.argmax(ll))
        NODE[m] = (ii, mp)
        if MODE != 'cluster':
            JS = [jitter(m, cl_[i].z, ii[i], rng, cub[(idx[i], m)][1]) for i in range(N)]
        for v in vs:
            nm = v.split('.')[1]; arr = np.array([cub[(idx[i], m)][1][nm].ravel() for i in range(N)])
            S[v] = np.take_along_axis(arr, ii, 1) if MODE == 'cluster' else np.array([j[nm] for j in JS]); Pt[v] = arr[np.arange(N), mp]
        if ref:
            rr = [noiseless_ref(c, gtrue[i], m, M[i], lc[i], sh[i]) for i, c in enumerate(cl_)]
            for v in vs: R[v] = np.array([r[v.split('.')[1]] for r in rr])
    rows = []
    for a, b in (pairs if pairs is not None else all_pairs()):
        if a not in S or b not in S: continue
        lp = np.zeros((N, K)); dmv = [v for v in (a, b) if '.' in v]
        if dmv:
            m = dmv[0].split('.')[0]; ii = NODE[m][0]
            for i in range(N):
                tab = pi_tab(idx[i], m, tuple(dmv)); lp[i] = pi_at(tab, [S[v][i] for v in dmv])
        r, p, sl = naive(Pt[a], Pt[b]); rref = np.corrcoef(R[a], R[b])[0, 1] if (ref and a in R and b in R and np.std(R[a]) > 0 and np.std(R[b]) > 0) else np.nan
        h = hier(S[a], S[b], lp, rref); sref = rref * R[b].std() / R[a].std() if np.isfinite(rref) else np.nan
        rows.append(dict(scen=str(spec), seed=seed, a=a, b=b, nr=r, np_=p, nslope=sl, rref=rref, sref=sref, **h))
    return rows


# ------------------------------------------------------------------ jobs / CLI
def job(a): return run_mock(*a)


def scen_null(n):
    return [({'truth': 'nfw'}, s) for s in range(n)] + [({'truth': 'beta'}, s) for s in range(n)]


def scen_inject(n, nref=6):
    out = []
    pairs_dm = lambda m, vs: [(v, o) for v in vs for o in OTHER]
    for rho in (0.3, 0.5, 0.7):
        for Y in ('rc', 'beta', 'n0', 'Mgas', 'Mstar'):
            for var in ('M', 'c'):
                pr_ = [(v, Y) for m in MODELS for v in dm_vars(m) if not v.endswith('.shape')]
                out += [(({'truth': 'nfw', 'inj': (var, Y, rho)}), s, pr_, s < nref) for s in range(n)]
            for m in ('gnfw', 'beta', 'einasto'):
                pr_ = [(v, Y) for v in dm_vars(m)]
                out += [(({'truth': m, 'inj': ('shape', Y, rho)}), s, pr_, s < nref) for s in range(n)]
    for B in (0.5, 1.0, 2.0):
        pr_ = [(v, 'z') for m in MODELS for v in dm_vars(m)]
        out += [(({'truth': 'nfw', 'inj': ('B', B)}), s, pr_, s < nref) for s in range(n)]
    return out


def scen_xx(n):
    out = []
    for A, B in itertools.combinations(OTHER, 2):
        if B == 'z' or {A, B} & {'fgas'} or ({A, B} & {'Mgas'} and {A, B} & {'rc', 'beta', 'n0'}): continue
        for rho in (0.3, 0.5, 0.7):
            out += [(({'truth': 'nfw', 'inj': ('XX', A, B, rho)}), s, [(A, B)], False) for s in range(n)]
    return out


def runjobs(jobs_, nj, name):
    from joblib import Parallel, delayed
    t = time.time(); init(nj)
    res = Parallel(n_jobs=nj, batch_size=1)(delayed(job)(j) for j in jobs_)
    d = pd.DataFrame([r for rr in res for r in rr]); name = name if MODE == 'cluster' else f'{name}_{MODE}'; d.to_csv(OUT / f'{name}.csv.gz', index=False); print(name, len(d), 'rows', round(time.time() - t), 's'); return d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--n', type=int, default=80); ap.add_argument('--jobs', type=int, default=12); a = ap.parse_args()
    if a.cmd == 'cubes': init(a.jobs); print('cubes ok', len(_G['cls']), 'templates')
    elif a.cmd == 'null': runjobs([(s, sd) for s, sd in scen_null(a.n)], a.jobs, 'null')
    elif a.cmd == 'inject': runjobs([(s, sd, p, r) for s, sd, p, r in scen_inject(a.n, nref=4)], a.jobs, 'inject')
    elif a.cmd == 'xx': runjobs([(s, sd, p, r) for s, sd, p, r in scen_xx(a.n)], a.jobs, 'xx')
    elif a.cmd == 'selftest': import selftest; selftest.main()
    elif a.cmd == 'report': import report; report.main()


if __name__ == '__main__': main()
