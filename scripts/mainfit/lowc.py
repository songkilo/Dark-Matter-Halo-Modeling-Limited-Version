"""Low-c check: NFW hierarchical re-fits with variants (miscentring marginalised, lit-mass prior, no baryon subtraction = total-mass fit, 2-halo off, radial cuts).
python scripts/mainfit/lowc.py cubes|fit|table [--jobs 9]. Same grids/hierarchy/emcee as mf.py (NFW, trend). Outputs: outputs/mainfit/lowc/."""
import sys, copy, argparse, json, warnings; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, mf
from scipy.special import logsumexp
T, P = mf.T, mf.P
OUTD = mf.OUT / 'lowc'; OUTD.mkdir(exist_ok=True)
FG, SG = [0.05, 0.15, 0.25, 0.35, 0.45], [0.04, 0.08, 0.15, 0.25]     # marginalised miscentring: f ~ U(0,0.5), sigma_off log-uniform 0.03-0.3 Mpc (grid midpoints)
V = {'base_refit': dict(), 'mis0': dict(mis=[(0.0, 0.1)]), 'misM': dict(mis=[(f, s) for f in FG for s in SG]),
     'lit': dict(lit=True), 'misM_lit': dict(mis=[(f, s) for f in FG for s in SG], lit=True),
     'total': dict(nobary=True), 'total_misM': dict(nobary=True, mis=[(f, s) for f in FG for s in SG]),
     'no2h': dict(b2h=0.0), 'rmax1.2': dict(rmax=1.2), 'rmax1.5': dict(rmax=1.5), 'rmin0.5': dict(rmin=0.5), 'rmin0.5_rmax1.5': dict(rmin=0.5, rmax=1.5)}


def prep(cl, o):
    cl = copy.copy(cl); ok = (cl.R >= o.get('rmin', 0)) & (cl.R <= o.get('rmax', 99))
    for a in ('R', 'sc', 'g', 'ds_gas', 'ds_star', 'Sb', 'eg', 'es'): setattr(cl, a, getattr(cl, a)[ok])
    cl.cov = cl.cov[np.ix_(ok, ok)]
    cl.C = cl.cov + (0 if o.get('nobary') else np.outer(cl.eg, cl.eg) + np.outer(cl.es, cl.es))
    cl.Cinv = np.linalg.inv(cl.C); cl.logdet = np.linalg.slogdet(cl.C)[1]
    if o.get('nobary'): T.zero_baryons(cl)
    return cl


def cube_nfw(cl, o):
    mod = P.MODELS['nfw']; gy = mf.GY['c']; mis = o.get('mis', [(mf.FMIS, mf.SIGOFF)]); b2 = o.get('b2h', 1.0)
    d2, S2 = T._twohalo_unit(round(cl.z, 3)); lR = np.log(cl.R); lRG = np.log(T.RG); bias = {M: T._bias(10 ** M, cl.z) for M in mf.GM}
    L = np.full((len(mf.GM), len(gy), 1), -np.inf); base = cl.ds_gas + cl.ds_star; Ci = cl.Cinv; n = len(cl.R); const = -0.5 * (cl.logdet + n * np.log(2 * np.pi))
    scs = np.array([cl.sc * (1 + cl.dlnsc * mf.SIGDZ * x) for x in mf.GHX])
    for i, M in enumerate(mf.GM):
        for j, y in enumerate(gy):
            try: p = P.from_M200_c(mod, M, 10 ** y, None, cl.z); S = mod.sigma(T.RG, p)
            except Exception: continue
            if not np.all(np.isfinite(S)): continue
            ll = []
            for f, s in mis:
                Sm = T._miscentre(S, f, s) if f > 0 else S; ds = T._mean_in(T.RG, Sm) - Sm; ds = ds + b2 * bias[M] * d2; Sm = Sm + b2 * bias[M] * S2
                di = np.interp(lR, lRG, ds) + base; Si = np.interp(lR, lRG, Sm) + cl.Sb; den = np.maximum(1 - cl.fb * scs * Si[None], 0.05); pr = scs * di[None] / den
                r0 = cl.g[None] - pr; Cr = r0 @ Ci; Cp = pr @ Ci; d0 = np.einsum('kb,kb->k', Cr, r0); bb = np.einsum('kb,kb->k', Cp, r0); A = np.einsum('kb,kb->k', Cp, pr) + 1 / mf.SIGM ** 2
                ll.append(logsumexp(-0.5 * d0 + bb ** 2 / (2 * A) - np.log(mf.SIGM * np.sqrt(A)) + const, b=mf.GHW))
            L[i, j, 0] = logsumexp(ll) - np.log(len(ll))
    return np.nan_to_num(L, nan=-np.inf, neginf=-np.inf)


def job(name, v):
    return cube_nfw(prep(mf.load_cluster(name), V[v]), V[v])


def lit_prior():
    import config, calib as C
    sys.path.insert(0, str(mf.ROOT / 'scripts' / 'mocks_D')); lm = C.lit_masses(); t = pd.read_csv(mf.OUT / 'sample.csv')
    return np.array([lm[config._norm(n)] for n in t.cluster])


def get_L(v, jobs):
    f = OUTD / f'cube_{v}.npz'
    if f.exists(): return np.load(f)['L']
    from joblib import Parallel, delayed
    t = pd.read_csv(mf.OUT / 'sample.csv'); L = np.array(Parallel(n_jobs=jobs)(delayed(job)(n, v) for n in t.cluster)); np.savez_compressed(f, L=L); return L


def with_lit(L, sd=0.2, off=-0.05):
    lit = lit_prior(); return L - 0.5 * ((mf.GM[None, :, None, None] - (lit[:, None, None, None] + off)) / sd) ** 2


def fit(v, jobs):
    z = np.load(mf.OUT / 'cubes_main.npz', allow_pickle=True)['z']; L = get_L(v, jobs)
    if V[v].get('lit'): L = with_lit(L)
    from joblib import Parallel, delayed
    def run(seed):
        h = mf.Hier('nfw', z, L, True); ch, lp, tau = mf.run_emcee(h, seed, nsteps=4000, burn=1500); return ch.reshape(-1, ch.shape[-1]), h.names
    r = Parallel(n_jobs=2)(delayed(run)(s) for s in (11, 12)); flat = np.concatenate([x[0] for x in r]); np.savez_compressed(OUTD / f'hyper_{v}.npz', flat=flat[::10].astype(np.float32), names=np.array(r[0][1]))
    return flat, r[0][1]


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--jobs', type=int, default=9); ap.add_argument('--only', default=''); a = ap.parse_args()
    vs = [x for x in V if (not a.only or x in a.only.split(','))]
    if a.cmd == 'cubes':
        for v in vs:
            import time; t0 = time.time(); L = get_L(v, a.jobs); print(v, L.shape, f'{time.time() - t0:.0f}s', flush=True)
    if a.cmd == 'fit':
        for v in vs:
            fl, nm = fit(v, a.jobs); print(v, dict(zip(nm, np.median(fl, 0).round(3))), flush=True)
