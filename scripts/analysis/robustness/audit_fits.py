"""Final-audit refits (5 models via res_fit.HierR; SIDM via sidm_xfit.HSX). python audit_fits.py <task> [nj]
tasks: proj_spec | proj_ew   (ACCEPT T divided by forward-projection factors rho, clipped [0.5,1.3]) ; drop2744 (A2744 removed from WL+SL+X-ray) ; both for gnfw/5 models and sidm
       nt (non-thermal rerun, init from base posterior, 4 chains x 10000) ; kloo_<variant> (exact leave-one-cluster-out refits for models with Pareto-k>0.7)
Outputs outputs/analysis/robustness/<task>.json"""
import sys, json, pathlib, warnings, time; warnings.filterwarnings('ignore')
HERE = pathlib.Path(__file__).parent; ROOT = HERE.parents[2]
for p in (ROOT / 'scripts/analysis/wlsl_hse', ROOT / 'scripts/analysis/sidm', HERE): sys.path.insert(0, str(p))
import numpy as np, pandas as pd, acc_lib as A, mf, lib, multi_fit as MF, res_fit as R, hse_fit as F, projT as PJ
from joblib import Parallel, delayed
OUT = ROOT / 'outputs/analysis/robustness'; OUT.mkdir(exist_ok=True)
def patch_proj(mode):
    inv = A.H.inventory().set_index('cluster'); d = A.load(); tab = {}
    for n, acc in A.MAP.items():
        if n in inv.index and inv.loc[n].sl: r, rho = PJ.rho_factors(n, acc, mode, d=d); tab[acc] = np.clip(rho, 0.5, 1.3)
    orig = A.prof
    def prof(dd, acc, rmin=0.05, rmax=None):
        p = orig(dd, acc, rmin, rmax)
        if acc in tab:
            full = orig(dd, acc, 0.05, 1.0)
            if len(full) == len(tab[acc]):
                rho = pd.Series(tab[acc], index=full.index).reindex(p.index).values; p = p.copy(); p['Tx'] = p.Tx / rho; p['Txe'] = p.Txe / rho
        return p
    A.prof = prof; return tab
def sample(h, seed, nw, nsteps, burn, init=None):
    import emcee
    rng = np.random.default_rng(seed)
    if init is None: pri = rng.uniform(h.lo, h.hi, (1500, h.k)); lp = np.array([h.lp(t) for t in pri]); p0 = pri[np.argsort(lp)[-nw:]]
    else: p0 = init[rng.choice(len(init), nw, replace=False)]
    p0 = np.clip(p0 + 0.01 * (h.hi - h.lo) * rng.standard_normal(p0.shape), h.lo + 1e-6, h.hi - 1e-6)
    s = mf.sampler(h, nw, seed); s.run_mcmc(p0, nsteps, progress=False)
    try: tau = s.get_autocorr_time(discard=burn, tol=0)
    except Exception: tau = np.full(h.k, np.nan)
    return s.get_chain(discard=burn).astype(np.float32), tau
def subset(L, z, hs, keep):
    h2 = dict(Q=hs['Q'][:, keep], c0=hs['c0'][keep], on=hs['on'][keep]); return L[keep], z[keep], h2
def fit5(Dt, inv, tag, o, models, keep=None, nsteps=4000, burn=1300, nchain=2, nj=6, init=None, bm=(0.2, 0.1), kloo=False):
    keep = np.ones(Dt.N, bool) if keep is None else keep; L = {m: Dt.C(m, int(A.SALP))[keep] for m in models}; z = Dt.z[keep]; hs = {}
    for m in models: _, _, hs[m] = subset(Dt.C(m, int(A.SALP)), Dt.z, R.arrays(Dt, inv, m, o), keep)
    def job(m, sd):
        h = R.HierR(m, z, L[m], hs[m], *bm); ch, tau = sample(h, 7000 + sd + 11 * lib.MODELS.index(m), 40, nsteps, burn, None if init is None else init.get(m)); return m, sd, ch, tau
    res = Parallel(n_jobs=nj)(delayed(job)(m, sd) for m in models for sd in range(nchain)); pw = {}; hy = {}; N = len(z); hh = {}
    for m in models:
        r = [x for x in res if x[0] == m]; h = R.HierR(m, z, L[m], hs[m], *bm); hh[m] = h; chains = [x[2].astype(float) for x in r]; cv = mf.convergence(chains, h.names, [x[3] for x in r])
        flat = np.concatenate([c.reshape(-1, c.shape[-1]) for c in chains]); el, pk, _ = mf.loo_pointwise(h, flat); pw[m] = [el.copy(), pk.copy()]; hy[m] = (h.names, flat, cv)
    kl = {}
    if kloo:                                                      # exact LOO for clusters with k>0.7
        for m in models:
            for i in np.nonzero(pw[m][1] > 0.7)[0]:
                kp = np.ones(N, bool); kp[i] = False; Lm, zm, hm = L[m][kp], z[kp], dict(Q=hs[m]['Q'][:, kp], c0=hs[m]['c0'][kp], on=hs[m]['on'][kp]); h2 = R.HierR(m, zm, Lm, hm, *bm)
                outs = Parallel(n_jobs=min(nj, 3))(delayed(lambda sd: sample(h2, 9100 + sd + 3 * int(i), 40, nsteps, burn, None)[0])(sd) for sd in range(3)); fl = np.concatenate([c.reshape(-1, c.shape[-1]) for c in outs]).astype(float)
                th = fl[np.random.default_rng(1).choice(len(fl), 600, replace=False)]; ll = np.array([hh[m].per_cluster(t)[i] for t in th]); old = pw[m][0][i]
                pw[m][0][i] = float(np.log(np.mean(np.exp(ll - ll.max()))) + ll.max()); kl[f'{m}:{i}'] = [float(old), float(pw[m][0][i]), float(pw[m][1][i])]
    out = dict(tag=tag, opts={k: v for k, v in o.items()}, N=int(N), n_x=int(hs[models[0]]['on'].sum()), exactloo=kl, models={}); ref = 'gnfw' if 'gnfw' in models else models[0]
    for m in models:
        names, flat, cv = hy[m]; d = pw[m][0] - pw[ref][0]; e = dict(elpd=float(pw[m][0].sum()), d_vs_gnfw=float(d.sum()), se=float(np.sqrt(N * d.var(ddof=1))) if m != ref else 0.0, kmax=float(pw[m][1].max()), nk07=int((pw[m][1] > 0.7).sum()), rhat=float(cv.rhat.max()), elpd_i=[float(x) for x in pw[m][0]])
        q = lambda x: [float(np.percentile(x, p)) for p in (16, 50, 84)]; e['b0'] = q(flat[:, names.index('b0')]); e['sigb'] = q(flat[:, names.index('sigb')]); e.update(F.popstats(m, names, flat, float(np.median(z)))); out['models'][m] = e
    json.dump(out, open(OUT / f'{tag}.json', 'w'), indent=1)
    print(tag, {m: (round(e['d_vs_gnfw'], 1), round(e['se'], 1), round(e['kmax'], 2), round(e['rhat'], 3), e.get('gamma'), e['rm2']) for m, e in out['models'].items()}, flush=True); return out
def sidm_task(tag, keep_fn=None, nsteps=3000, o=None):
    import sidm_fit as SF, sidm_xfit as SX
    o = o or {}; Dt = SF.SData('sidm'); inv = A.H.inventory().set_index('cluster'); hs = SX.sidm_arrays(Dt, inv, o); L = Dt.C('sidm', 0); keep = np.ones(Dt.N, bool)
    if keep_fn: keep = keep_fn(Dt)
    L2, z2, hs2 = subset(L, Dt.z, hs, keep); h = SX.HSX(z2, L2, hs2, None, 'free'); chains, taus = [], []
    r = Parallel(n_jobs=2)(delayed(lambda sd: SF.fit(h, 5100 + sd, nw=40, nsteps=nsteps, burn=int(nsteps * 0.35)))(sd) for sd in range(2))
    for ch, tau in r: chains.append(ch.astype(float)); taus.append(tau)
    cv = mf.convergence(chains, h.names, taus); flat = np.concatenate([c.reshape(-1, c.shape[-1]) for c in chains]); el, pk, _ = mf.loo_pointwise(h, flat, ndraw=600)
    out = dict(tag=tag, N=int(keep.sum()), rhat_max=float(cv.rhat.max()), kmax=float(pk.max()), elpd=float(el.sum())); out.update(SF.summ(flat, h.names)); json.dump(out, open(OUT / f'{tag}_sidm.json', 'w'), indent=1); print(out, flush=True)
if __name__ == '__main__':
    task = sys.argv[1]; nj = int(sys.argv[2]) if len(sys.argv) > 2 else 6; Dt = MF.Data(); inv = A.H.inventory().set_index('cluster'); M5 = lib.MODELS
    if task in ('proj_spec', 'proj_ew'):
        patch_proj('spec' if task == 'proj_spec' else 'ew'); fit5(Dt, inv, task, {}, M5, nj=nj, kloo=True)
    elif task == 'proj_sidm': patch_proj('spec'); sidm_task('proj_spec')
    elif task == 'proj_ew_sidm': patch_proj('ew'); sidm_task('proj_ew')
    elif task == 'drop2744':
        keep = np.array([n != 'Abell2744' for n in Dt.names]); assert keep.sum() == Dt.N - 1; fit5(Dt, inv, task, {}, M5, keep=keep, nj=nj, kloo=True)
    elif task == 'jack':                                          # leave-one-cluster-out gamma of the joint WL+SL+X fit (gNFW)
        res = {}
        for i, n in enumerate(Dt.names):
            keep = np.arange(Dt.N) != i; o = fit5(Dt, inv, 'jack_tmp', {}, ['gnfw'], keep=keep, nsteps=3000, burn=1000, nj=nj); res[n] = dict(gamma=o['models']['gnfw']['gamma'], rhat=o['models']['gnfw']['rhat'])
        json.dump(res, open(OUT / 'jack.json', 'w'), indent=1); (OUT / 'jack_tmp.json').unlink()
    elif task == 'drop2744_sidm': sidm_task('drop2744', keep_fn=lambda D: np.array([n != 'Abell2744' for n in D.names]))
    elif task == 'base_sidm': sidm_task('base_rerun')
    elif task == 'nt':
        base = np.load(A.CAC / 'rfit_r100.npz')['flat']; hb = R.HierR('gnfw', Dt.z, Dt.C('gnfw', 0), R.arrays(Dt, inv, 'gnfw', dict(rmin=0.1))); init = {}
        for m in ('nfw', 'gnfw'):
            h = R.HierR(m, Dt.z, Dt.C(m, 0), R.arrays(Dt, inv, m, dict(rmin=0.1, nt=True))); ini = np.zeros((len(base), h.k))
            for j, nme in enumerate(h.names): ini[:, j] = base[:, hb.names.index(nme)] if nme in hb.names else (0.2 if nme == 'b0' else 0.2)
            init[m] = ini
        fit5(Dt, inv, 'nt_r100_rerun', dict(rmin=0.1, nt=True), ['nfw', 'gnfw'], nsteps=10000, burn=3000, nchain=4, nj=nj, init=init)
    elif task.startswith('kloo_'):
        v = task[5:]; fit5(Dt, inv, task, R.VAR[v], M5, nj=nj, nsteps=5000, burn=1700, nchain=3, kloo=True)
