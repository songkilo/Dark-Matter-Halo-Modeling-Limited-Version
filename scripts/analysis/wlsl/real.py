"""Real hierarchical WL vs WL+SL(naive) vs WL+SL(sys) on the 20 SL clusters, 5 models, trend and no-trend; convergence, PSIS-LOO, stacking weights.
python real.py"""
import sys, warnings, json; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent)); warnings.filterwarnings('ignore')
import lib, numpy as np, pandas as pd, mf
names = lib.sl_clusters(); N = len(names)
Dm = {m: [lib.load(n, m) for n in names] for m in lib.MODELS}; z = np.array([float(Dm['nfw'][i]['z']) for i in range(N)])
Lwl = {m: np.array([lib.wl_loglike(Dm[m][i], Dm[m][i]['g']) for i in range(N)]) for m in lib.MODELS}
C = {'WL': Lwl,
     'WL+SL naive': {m: Lwl[m] + np.array([lib.sl_loglike(Dm[m][i], *Dm[m][i]['thE'][:2], False) for i in range(N)]) for m in lib.MODELS},
     'WL+SL sys': {m: Lwl[m] + np.array([lib.sl_loglike(Dm[m][i], *Dm[m][i]['thE'][:2], True) for i in range(N)]) for m in lib.MODELS}}
def stack(el):  # el [models, N] pointwise elpd -> stacking weights
    from scipy.optimize import minimize
    p = np.exp(el - el.max(0)); k = len(p)
    f = lambda a: -np.sum(np.log(np.maximum((np.exp(a - a.max()) / np.exp(a - a.max()).sum()) @ p, 1e-300)))
    a = minimize(f, np.zeros(k)).x; w = np.exp(a - a.max()); return w / w.sum()
from joblib import Parallel, delayed
def job(cond, m, tr, sd):
    h = mf.Hier(m, z, C[cond][m], tr); ch, lp, tau = mf.run_emcee(h, 500 + sd + 7 * lib.MODELS.index(m), nw=40, nsteps=5000, burn=1500); return cond, m, tr, sd, ch, tau
jobs = [(c, m, tr, sd) for c in C for m in lib.MODELS for tr in (False, True) for sd in range(2) if (not tr or c != 'WL+SL naive')]
res = Parallel(n_jobs=int(__import__('os').environ.get('NJ', 1)))(delayed(job)(*j) for j in jobs)
conv, loo, hyp = [], [], {}
for cond in C:
    for tr in (False, True):
        if tr and cond == 'WL+SL naive': continue
        pw = {}
        for m in lib.MODELS:
            r = [x for x in res if x[:3] == (cond, m, tr)]; h = mf.Hier(m, z, C[cond][m], tr); chains = [x[4].astype(float) for x in r]
            cv = mf.convergence(chains, h.names, [x[5] for x in r]); cv['cond'] = cond; cv['model'] = m; cv['trend'] = int(tr); conv.append(cv)
            flat = np.concatenate([c.reshape(-1, c.shape[-1]) for c in chains]); el, pk, ploo = mf.loo_pointwise(h, flat); pw[m] = (el, pk, ploo)
            hyp[f'{cond}|{m}|{int(tr)}'] = flat[::max(1, len(flat) // 4000)].astype(np.float32)
        best, tot, d, se, dec = lib.rule({m: pw[m][:2] for m in pw}); w = stack(np.array([pw[m][0] for m in lib.MODELS]))
        for k, m in enumerate(lib.MODELS):
            loo.append(dict(cond=cond, trend=int(tr), model=m, elpd=tot[m], dELPD=d[m], se=se[m], best=best, decisive=dec[m], stack_w=w[k], p_loo=pw[m][2], kmax=pw[m][1].max(), nk07=int((pw[m][1] > 0.7).sum())))
        np.savez_compressed(lib.OUT / f'loo_pw_{cond.replace("+","_").replace(" ","")}_{int(tr)}.npz', **{m: np.vstack(pw[m][:2]) for m in pw}, names=np.array(names))
pd.concat(conv).to_csv(lib.OUT / 'real_convergence.csv', index=False); pd.DataFrame(loo).to_csv(lib.OUT / 'real_loo.csv', index=False)
np.savez_compressed(lib.OUT / 'real_hyper.npz', **hyp)
print(pd.DataFrame(loo).round(2).to_string())
