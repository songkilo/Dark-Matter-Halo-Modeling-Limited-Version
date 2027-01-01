"""Mock power/feasibility of candidate discovery tests T1..T5 (mocks only; NO real-data population fit).
python scripts/relations/power_tests.py cubes | T1 | T2 | T3 | T4 | T5 [--n 150 --jobs 18]  -> outputs/ideas/<test>.json
Machinery reused: mocks_D/calib.py (clean, DM grid, LOGWM, lit masses), model/forward_total.py (predict, theta_E_model), mocks.duffy_c.
Noise = REAL v2 per-cluster covariances (outputs/shapes/<cl>_gt_v2.json cov_total + components_<cl>_v2.json baryon rank-1 errors).
Sample: the v2-ready clusters (templates) -> N=54 by random resampling of templates (as power.py); N=30 also reported.
Population fit: grid-marginal hierarchical model on per-cluster (logM-marginalised) likelihood cubes; mean = Duffy + mu + B x, scatter s in
[0.08,0.5] dex marginalised (flat). No emcee (grids) => cheap; detect = 95% CI of B (or mu-offset) excludes 0."""
import os
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(v, '1')
import sys, json, zlib, copy, argparse, warnings
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import logsumexp
ROOT = Path(__file__).resolve().parents[2]
for p in ('', 'scripts', 'scripts/model', 'scripts/mocks_D'): sys.path.insert(0, str(ROOT / p))
import config, mocks, forward_total as T, calib as C
OUT = ROOT / 'outputs' / 'ideas'; OUT.mkdir(parents=True, exist_ok=True); CACHE = OUT / 'cubes_v2.npz'
DM, LOGWM = C.DM, C.LOGWM                       # logM offsets, prior weights (N(lit,0.3))
DC = np.linspace(-0.6, 0.6, 33)                 # log10 c offset around Duffy
GG = np.arange(0.0, 1.301, 0.1)                 # gNFW inner slope grid
DC4 = np.linspace(-0.5, 0.5, 11); DM4 = np.linspace(-0.6, 0.6, 9); LW4 = -0.5 * (DM4 / 0.3) ** 2; LW4 = LW4 - logsumexp(LW4)
SGRID = np.array([0.08, 0.12, 0.17, 0.24, 0.34, 0.5]); SC_TRUE = 0.1


def fname(n): return config.FNAME(n) if hasattr(config, 'FNAME') else n.replace(' ', '_')


def load_clusters():
    r = pd.read_csv(ROOT / 'outputs/dm_isolation/readiness_v2.csv'); lm = C.lit_masses(); cls = []
    for n in r[r.ready].cluster:
        k = n.replace(' ', '_'); g = json.load(open(ROOT / 'outputs/shapes' / f'{k}_gt_v2.json')); c = json.load(open(ROOT / 'outputs/dm_isolation' / f'components_{k}_v2.json'))
        cl = T.Cluster.__new__(T.Cluster); cl.name = n; cl.z = g['z_l']; cl.R = np.array(g['R_bin']); cl.sc = np.array(g['sc_bar']); cl.g = np.array(g['g_t']); cl.cov = np.array(g['cov_total'])
        cl.fb = g['fb']; cl.dlnsc = 0.0; cl.snr = g.get('snr_quad')
        cl.ds_gas = np.array(c['g_gas']['med']) / cl.sc; cl.ds_star = np.array(c['g_star']['med']) / cl.sc
        e = lambda kk: 0.5 * (np.array(c[kk]['hi84']) - np.array(c[kk]['lo16'])); cl.eg, cl.es = e('g_gas'), e('g_star')
        tc = T.Cluster(k); assert len(tc.R) == len(cl.R); cl.ds_gas, cl.ds_star, cl.Sb = tc.ds_gas, tc.ds_star, tc.Sb; cl.thE = thE_of(n); cl.lit = lm.get(config._norm(n), 14.9); cl.fstar = c['at_1Mpc']['star_over_total'][0]; cl.fgas = c['at_1Mpc']['gas_over_total'][0]
        cl = C.clean(cl); cl.lcD = float(np.log10(mocks.duffy_c(cl.lit, cl.z)))
        if not np.isfinite(cl.fstar) or cl.fstar <= 0: cl.fstar = 0.01
        cls.append(cl)
    return cls


def thE_of(name):
    for r in pd.read_csv(ROOT / 'data/sl/theta_E.csv').itertuples():
        if config._norm(r.cluster) == config._norm(name) and 'not comparable' not in str(r.note): return (float(r.theta_E_arcsec), float(r.err), float(r.z_source))


def nobar(cl):
    c = copy.copy(cl); c.ds_gas = np.zeros_like(cl.ds_gas); c.ds_star = np.zeros_like(cl.ds_star); return c


def pr(cl, M, c, sh=None, model='nfw'): return T.predict(cl, dict(logM200=M, c=c, shape=sh, b2h_scale=0), model)


def _cube(cl):
    lM = cl.lit + DM; lc = cl.lcD + DC; nb = nobar(cl)
    PD = np.array([[pr(cl, M, 10 ** c) for c in lc] for M in lM]); PT = np.array([[pr(nb, M, 10 ** c) for c in lc] for M in lM])
    # gNFW (+theta_E) cubes on the coarse grid for T4
    lM4 = cl.lit + DM4; lc4 = cl.lcD + DC4
    PG = np.array([[[pr(cl, M, 10 ** c, g, 'gnfw') for g in GG] for c in lc4] for M in lM4])
    TG = None
    if cl.thE:
        c2 = copy.copy(cl); TG = np.array([[[T.theta_E_model(c2, dict(logM200=M, c=10 ** c, shape=g, b2h_scale=0), 'gnfw') for g in GG] for c in lc4] for M in lM4])
    return PD, PT, PG, TG


def get_cubes(cls, jobs):
    if CACHE.exists():
        d = np.load(CACHE, allow_pickle=True); return list(d['cubes'])
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=jobs)(delayed(_cube)(c) for c in cls)
    arr = np.empty(len(res), dtype=object)
    for i, r in enumerate(res): arr[i] = r
    np.savez_compressed(CACHE, cubes=arr); return res


def llgrid(cl, P, g):
    d = g - P; return -0.5 * np.einsum('...b,bc,...c->...', d, cl.Cinv, d)            # [M, c, ..]


def Lc_of(ll):                                           # marginalise logM (axis 0, prior N(lit,0.3))
    return logsumexp(ll + LOGWM.reshape((-1,) + (1,) * (ll.ndim - 1)), axis=0)


def noise(cl, rng, ns=1.0): return ns * np.linalg.cholesky(cl.C) @ rng.standard_normal(len(cl.R))


def popgrid(Lc, x, bmax=0.0, nmu=41, nb=41):
    """Lc [N, nc] log-lik on DC offsets (flat prior). Pop model offset ~ N(mu + B x, s). Returns grids and log-post[mu,B] (s marginalised)."""
    N = len(Lc); MU = np.linspace(-0.5, 0.5, nmu); BB = np.linspace(-bmax, bmax, nb) if bmax > 0 else np.array([0.0]); x = np.zeros(N) if x is None else x
    Lm = Lc - Lc.max(1, keepdims=True); W = np.exp(Lm); lp = np.zeros((len(SGRID), nmu, len(BB)))
    mean = MU[None, :, None] + BB[None, None, :] * x[:, None, None]                      # [N, mu, B]
    for k, s in enumerate(SGRID):
        K = np.exp(-0.5 * ((DC[None, :, None, None] - mean[:, None]) / s) ** 2) / s       # [N, c, mu, B]
        lp[k] = np.log(np.einsum('ic,icmb->imb', W, K) + 1e-300).sum(0)
    lp = logsumexp(lp, axis=0); return MU, BB, lp - logsumexp(lp)


def marg_ci(lp, ax):
    m = np.exp(lp - lp.max()); p = m.sum(axis=1 - ax) if lp.ndim == 2 else m
    return p / p.sum()


def summarize_post(grid, p):
    cdf = np.cumsum(p); q = lambda a: float(np.interp(a, cdf, grid)); mean = float((grid * p).sum()); sd = float(np.sqrt(((grid - mean) ** 2 * p).sum()))
    return dict(mean=mean, sd=sd, lo=q(0.025), hi=q(0.975), p95=q(0.95), p05=q(0.05))


_G = {}
def init(jobs=1):
    if not _G:
        cls = load_clusters(); _G['cls'] = cls; _G['cu'] = get_cubes(cls, jobs)
    return _G['cls'], _G['cu']


def sample_idx(n, N, rng):
    n0 = len(_G['cls'])
    return np.arange(n0) if N == n0 else np.concatenate([np.arange(n0), rng.choice(n0, N - n0)])


def truth_c(cl, off, rng): return 10 ** (cl.lcD + off + SC_TRUE * rng.standard_normal())


def mock_L(idx, offs, rng, ns, which=('D', 'T')):
    cls, cu = _G['cls'], _G['cu']; LD, LT = [], []
    for j, i in enumerate(idx):
        cl = cls[i]; M = cl.lit + 0.15 * rng.standard_normal(); g = pr(cl, M, truth_c(cl, offs[j], rng)); g = g + noise(cl, rng, ns)
        LD.append(Lc_of(llgrid(cl, cu[i][0], g)) if 'D' in which else None); LT.append(Lc_of(llgrid(cl, cu[i][1], g)) if 'T' in which else None)
    return (np.array(LD) if 'D' in which else None), (np.array(LT) if 'T' in which else None)


def pm(L):
    w = np.exp(L - L.max(1, keepdims=True)); w /= w.sum(1, keepdims=True); m = (w * DC).sum(1); return m, (w * (DC - m[:, None]) ** 2).sum(1)


# ---------------- T1 -----------------
def job_t1(a):
    N, ns, i, scale = a; init(); rng = np.random.default_rng(zlib.crc32(f't1{N}{ns}{i}'.encode())); cls = _G['cls']
    idx = sample_idx(len(cls), N, rng); LD, LT = mock_L(idx, np.zeros(N), rng, ns); mD, _ = pm(LD); mT, _ = pm(LT)
    return dict(N=N, ns=ns, i=i, dpair=float(np.mean(mT - mD)) * np.log(10), mD=float(mD.mean()), mT=float(mT.mean()),
                sd_pair_cl=float(np.std((mT - mD) * np.log(10))))


# ---------------- T2/T3 -----------------
def covariate(kind, idx, rng):
    cls = _G['cls']; n = len(idx)
    if kind == 'binary': x = np.where(rng.permutation(n) < n // 2, -0.5, 0.5)                  # relaxed vs disturbed (no flags: random)
    else:
        f = np.log10(np.array([cls[i].fstar for i in idx])); x = np.clip(f - f.mean(), -1.5 * f.std(), 1.5 * f.std())      # dex of f_star, winsorised at 1.5 sd (keeps offsets inside the c grid)
    return x


def job_trend(a):
    kind, N, ns, B, i = a; init(); rng = np.random.default_rng(zlib.crc32(f'tr{kind}{N}{ns}{B:.4f}{i}'.encode())); cls = _G['cls']
    idx = sample_idx(len(cls), N, rng); x = covariate(kind, idx, rng); x = x - x.mean()
    LD, _ = mock_L(idx, B * x, rng, ns, ('D',)); bmax = 3.0 / max(np.std(x), 1e-3) * 0.5 if kind != 'binary' else 1.5
    MU, BB, lp = popgrid(LD, x, bmax=bmax); pB = marg_ci(lp, 1); sB = summarize_post(BB, pB)
    return dict(kind=kind, N=N, ns=ns, B=B, i=i, **sB, xsd=float(np.std(x)), excl=bool(sB['lo'] > 0 or sB['hi'] < 0))


# ---------------- T4 -----------------
def job_t4(a):
    N, ns, gam, use_sl, i = a; init(); rng = np.random.default_rng(zlib.crc32(f't4{N}{ns}{gam}{use_sl}{i}'.encode())); cls, cu = _G['cls'], _G['cu']
    sl = [k for k, c in enumerate(cls) if c.thE]; idx = np.array(sl if N == 0 else sample_idx(len(cls), N, rng)); LL = []
    for i_ in idx:
        cl = cls[i_]; M = cl.lit + 0.15 * rng.standard_normal(); c = truth_c(cl, 0.0, rng)
        g = pr(cl, M, c, gam, 'gnfw') + noise(cl, rng, ns); PG, TG = cu[i_][2], cu[i_][3]
        ll = np.array([[llgrid(cl, PG[m, cc], g) for cc in range(len(DC4))] for m in range(len(DM4))])        # [M, c, g]
        if use_sl and cl.thE and TG is not None:
            c2 = copy.copy(cl); c2.thE = cl.thE; te = T.theta_E_model(c2, dict(logM200=M, c=c, shape=gam, b2h_scale=0), 'gnfw')
            if te > 0: ll = ll - 0.5 * ((TG - (te + cl.thE[1] * rng.standard_normal())) / cl.thE[1]) ** 2
        LL.append(logsumexp(ll + LW4[:, None, None], axis=0))                                                  # [c, g]
    LL = np.array(LL); ng = len(GG); MUc = np.linspace(-0.4, 0.4, 17); lp = np.zeros((len(MUc), ng))
    for a_, mu in enumerate(MUc):                       # shared mean c offset mu, scatter SC_TRUE (fixed), common gamma
        K = np.exp(-0.5 * ((DC4 - mu) / 0.15) ** 2)                                                   # scatter 0.1 + grid margin
        Lm = LL - LL.max(1, keepdims=True); lp[a_] = np.log(np.einsum('icg,c->ig', np.exp(Lm), K) + 1e-300).sum(0)
    pg = np.exp(logsumexp(lp, axis=0) - logsumexp(lp)); s = summarize_post(GG, pg); rc_frac = lambda g: max(0.0, (1 - g) / 2)       # r_c = r_s (1-g)/2
    return dict(N=len(idx), ns=ns, gam=gam, sl=use_sl, i=i, g_mean=s['mean'], g_sd=s['sd'], g_p05=s['p05'], g_p95=s['p95'], rc_ul=rc_frac(s['p05']), lo=s['lo'])


# ---------------- T5 -----------------
def gas_tab():
    g = pd.read_csv(ROOT / 'outputs/xray/gas_fits.csv'); g = g[(g.rc_kpc > 0) & (g.rc_kpc_err > 0)]
    return {config._norm(n): (rc, e) for n, rc, e in zip(g.name, g.rc_kpc, g.rc_kpc_err)}


def job_t5(a):
    N, ns, slope, i = a; init(); rng = np.random.default_rng(zlib.crc32(f't5{N}{ns}{slope}{i}'.encode())); cls, cu = _G['cls'], _G['cu']; gt = gas_tab()
    errs = np.array([e / rc for rc, e in gt.values()]); idx = sample_idx(len(cls), N, rng); ys, vs, zs = [], [], []
    for i_ in idx:
        cl = cls[i_]; M = cl.lit + 0.15 * rng.standard_normal(); lcT = cl.lcD + SC_TRUE * rng.standard_normal(); c = 10 ** lcT
        r200 = lambda m: (3 * 10 ** m / (4 * np.pi * 200 * T.P.rho_crit(cl.z))) ** (1 / 3); rs = r200(M) / c
        lr = np.log(0.2) + slope * np.log((1 + cl.z) / 1.3) + 0.25 * rng.standard_normal()                    # ln(rc_gas/rs_DM) truth, scatter 0.25
        e_ln = gt[config._norm(cl.name)][1] / gt[config._norm(cl.name)][0] if config._norm(cl.name) in gt else rng.choice(errs)
        lrc_obs = np.log(rs * 1e3) + lr + e_ln * rng.standard_normal()
        g = pr(cl, M, c) + noise(cl, rng, ns); ll = llgrid(cl, cu[i_][0], g) + LOGWM[:, None]; p = np.exp(ll - ll.max()); p /= p.sum()
        lM = (cl.lit + DM)[:, None]; lrs = np.log(r200_arr(cl, lM)) - np.log(10 ** (cl.lcD + DC))[None, :] - np.log(T.P.NFW.k(None))
        m = float((p * lrs).sum()); v = float((p * (lrs - m) ** 2).sum()); ys.append(lrc_obs - (m + np.log(1e3))); vs.append(v + e_ln ** 2); zs.append(np.log((1 + cl.z) / 1.3))
    y, v, z = np.array(ys), np.array(vs), np.array(zs); best = None
    for s in np.linspace(0.05, 0.6, 24):                  # ML intrinsic scatter, weighted LS
        w = 1 / (v + s ** 2); X = np.c_[np.ones_like(z), z]; A = X.T @ (X * w[:, None]); b = np.linalg.solve(A, X.T @ (w * y)); ll = -0.5 * (np.log(1 / w) + w * (y - X @ b) ** 2).sum()
        if best is None or ll > best[0]: best = (ll, s, b, np.linalg.inv(A))
    _, s, b, cov = best; return dict(N=N, ns=ns, slope=slope, i=i, mean=float(b[0]), slope_hat=float(b[1]), s_mean=float(np.sqrt(cov[0, 0])), s_slope=float(np.sqrt(cov[1, 1])), s_int=float(s))


def r200_arr(cl, lM): return (3 * 10 ** lM / (4 * np.pi * 200 * T.P.rho_crit(cl.z))) ** (1 / 3)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('test'); ap.add_argument('--n', type=int, default=150); ap.add_argument('--jobs', type=int, default=18); a = ap.parse_args()
    warnings.filterwarnings('ignore'); from joblib import Parallel, delayed
    cls = load_clusters(); print(len(cls), 'v2-ready clusters; SL:', sum(bool(c.thE) for c in cls), flush=True)
    if a.test == 'cubes': get_cubes(cls, a.jobs); print('cubes done'); return
    get_cubes(cls, a.jobs); run = lambda f, jobs: pd.DataFrame(Parallel(n_jobs=a.jobs)(delayed(f)(j) for j in jobs)); n = a.n
    if a.test == 'T1': d = run(job_t1, [(N, ns, i, 1) for N in (30, 54) for ns in (1.0, 0.6) for i in range(n)])
    elif a.test in ('T2', 'T3'):
        kind = 'binary' if a.test == 'T2' else 'cont'; r0 = run(job_trend, [(kind, N, ns, 0.0, i) for N in (30, 54) for ns in (1.0, 0.6) for i in range(n)])
        sd = r0.groupby(['N', 'ns']).sd.median(); r1 = run(job_trend, [(kind, N, ns, round(f * s, 4), i) for f in ((2.8, 3.5) if kind == 'cont' else (2.8,)) for (N, ns), s in sd.items() for i in range(n // 2)]); d = pd.concat([r0, r1])
    elif a.test == 'T4':
        jobs = [(N, ns, g, sl, i) for N in (0, 54) for ns in (1.0,) for g in (1.0, 0.5, 0.0) for sl in (False, True) for i in range(n)]
        d = run(job_t4, [j for j in jobs if not (j[0] == 54 and j[3])])
    elif a.test == 'T5': d = run(job_t5, [(N, ns, sl, i) for N in (30, 54) for ns in (1.0, 0.6) for sl in (0.0, 0.5) for i in range(n)])
    d.to_csv(OUT / f'{a.test}_samples.csv', index=False); print(a.test, 'done', len(d))


if __name__ == '__main__': main()
