"""Refit the main WL-only hierarchical model (trend=1, all 5 families) with clusters dropped.
python scripts/mainfit/drop_fit.py <tag> <cluster> [<cluster> ...]   (NJ env, default 5 processes)
-> outputs/mainfit/drop_<tag>/{loo.csv, loo_weights.csv, hyper.csv}; chains in outputs/mainfit/drop_<tag>/chains (not committed)."""
import os, sys, time, warnings; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import numpy as np, pandas as pd, mf
warnings.filterwarnings('ignore')
tag, drop = sys.argv[1], sys.argv[2:]
OD = mf.OUT / f'drop_{tag}'; CH = OD / 'chains'; CH.mkdir(parents=True, exist_ok=True)
t = pd.read_csv(mf.OUT / 'sample.csv'); sub = np.array([i for i, n in enumerate(t.cluster) if n not in drop]); assert len(sub) == len(t) - len(drop), 'unknown cluster'
NSEED = 2
CT = os.environ.get('DF_CUBES', 'main')       # sensitivity runs: cube tag (default main); drop tag must differ so the baseline outputs are untouched


def run(m, sd):
    f = CH / f'{m}_{sd}.npz'
    if f.exists(): return str(f)
    t0 = time.time(); _, ch, tau = mf.fit_job(('main', m, True, 1000 + sd + 17 * mf.MODELS.index(m), sub, False, CT))
    t_ = f.with_name('part_' + f.name); np.savez_compressed(t_, ch=ch.astype(np.float32), tau=tau, secs=time.time() - t0); os.replace(t_, f); return str(f)


if __name__ == '__main__':
    from joblib import Parallel, delayed
    Parallel(n_jobs=int(os.environ.get('NJ', 5)))(delayed(run)(m, sd) for m in mf.MODELS for sd in range(NSEED))
    z, cubes = mf.build_all(None, None, CT); z = np.asarray(z); el = {}; rows = []; hy = []
    for m in mf.MODELS:
        d = [np.load(CH / f'{m}_{sd}.npz') for sd in range(NSEED)]; chains = [x['ch'].astype(float) for x in d]
        h = mf.Hier(m, z[sub], cubes[m]['L'][sub], True); cv = mf.convergence(chains, h.names, [x['tau'] for x in d]); flat = np.concatenate([c.reshape(-1, c.shape[-1]) for c in chains])
        e, pk, ploo = mf.loo_pointwise(h, flat); el[m] = (e, pk, ploo, cv.rhat.max())
        hy.append(dict(model=m, **{n: float(np.median(flat[:, k])) for k, n in enumerate(h.names)}))
    tot = {m: el[m][0].sum() for m in mf.MODELS}; best = max(tot, key=tot.get)
    for m in mf.MODELS:
        dd = el[best][0] - el[m][0]; n = len(dd)
        rows.append(dict(model=m, N=n, elpd=tot[m], dELPD_vs_best=tot[m] - tot[best], se_diff=0.0 if m == best else float(np.sqrt(n * dd.var(ddof=1))), k_max=float(el[m][1].max()), rhat_max=float(el[m][3]), best=best))
    EL = np.column_stack([el[m][0] for m in mf.MODELS]); w = mf.stacking(EL); np.savez(OD / 'loo_pointwise.npz', elpd=EL, models=np.array(mf.MODELS))
    pd.DataFrame(rows).to_csv(OD / 'loo.csv', index=False); pd.DataFrame(dict(model=mf.MODELS, weight=w, weight_pbma=np.nan)).to_csv(OD / 'loo_weights.csv', index=False)
    pd.DataFrame(hy).to_csv(OD / 'hyper.csv', index=False)
    print(pd.DataFrame(rows).round(2).to_string()); print('stacking', dict(zip(mf.MODELS, np.round(w, 3))))
