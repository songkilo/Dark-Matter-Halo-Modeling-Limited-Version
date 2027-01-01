"""Post-process chains: convergence, PSIS-LOO, per-cluster posteriors (main), results tables. python scripts/mainfit/post.py"""
import sys, json, warnings; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import numpy as np, pandas as pd, mf
warnings.filterwarnings('ignore')
CH = mf.OUT / 'chains'; t = pd.read_csv(mf.OUT / 'sample.csv'); allix = np.arange(len(t))
V = {'main': (allix, False, 'main'), 'unflagged': (allix[t.unflagged.values], False, 'main'), 'snr3': (allix[t.snr3.values], False, 'main'),
     'sl': (allix, True, 'main'), 'm2': (allix, False, 'm2')}
res = {}; conv_rows = []; loo_rows = []; hyp_rows = []; elpd = {}
for v, (sub, sl, ct) in V.items():
    z, cubes = mf.build_all(None, None, ct)
    for tr in ([1, 0] if v == 'main' else [1]):
        for m in mf.MODELS:
            fs = sorted(CH.glob(f'{v}_{m}_{tr}_*.npz'))
            if not fs: continue
            d = [np.load(f) for f in fs]; chains = [x['ch'].astype(float) for x in d]; taus = [x['tau'] for x in d]
            L = cubes[m]['L'].copy()
            if sl: L = L + np.where(cubes[m]['hasSL'][:, None, None, None], cubes[m]['TE'], 0.0)
            h = mf.Hier(m, z[sub], L[sub], bool(tr)); cv = mf.convergence(chains, h.names, taus); cv['variant'] = v; cv['model'] = m; cv['trend'] = tr
            conv_rows.append(cv); flat = np.concatenate([c.reshape(-1, c.shape[-1]) for c in chains])
            el, pk, ploo = mf.loo_pointwise(h, flat); elpd[(v, m, tr)] = (el, pk, ploo)
            np.savez_compressed(mf.OUT / f'hyper_{v}_{m}_{tr}.npz', names=np.array(h.names), flat=flat[::max(1, len(flat) // 6000)].astype(np.float32), xm=h.xm)
            if v == 'main' and tr == 1:
                s, th = mf.cluster_posteriors(h, flat)
                np.savez_compressed(mf.OUT / f'samples_{m}.npz', samples=s.astype(np.float32), hyper=th.astype(np.float32), hyper_names=np.array(h.names),
                                    clusters=t.cluster.values[sub], z=z[sub], cols=np.array(['logM200', 'log10_c_m2' if m != 'beta' else 'log10_rc_Mpc', 'shape']))
            print(v, m, tr, 'rhat max', cv.rhat.max().round(4), 'ess min', cv.ess_bulk.min().round(0), 'kmax', pk.max().round(2), flush=True)
# LOO tables
for v in V:
    for tr in ([1, 0] if v == 'main' else [1]):
        ks = [m for m in mf.MODELS if (v, m, tr) in elpd]
        if not ks: continue
        tot = {m: elpd[(v, m, tr)][0].sum() for m in ks}; best = max(tot, key=tot.get)
        for m in ks:
            dd = elpd[(v, best, tr)][0] - elpd[(v, m, tr)][0]; n = len(dd); pk = elpd[(v, m, tr)][1]
            loo_rows.append(dict(variant=v, trend=tr, model=m, N=n, elpd=tot[m], dELPD_vs_best=tot[m] - tot[best], se_diff=0.0 if m == best else float(np.sqrt(n * dd.var(ddof=1))),
                                 p_loo=elpd[(v, m, tr)][2], k_max=float(pk.max()), n_k_gt_0p7=int((pk > 0.7).sum()), n_k_gt_1=int((pk > 1).sum()), best=best,
                                 decisive=bool(m != best and -(tot[m] - tot[best]) > 4 and -(tot[m] - tot[best]) > 2 * np.sqrt(n * dd.var(ddof=1)))))
pd.concat(conv_rows).to_csv(mf.OUT / 'convergence.csv', index=False); pd.DataFrame(loo_rows).to_csv(mf.OUT / 'loo.csv', index=False)
np.savez_compressed(mf.OUT / 'loo_pointwise.npz', **{f'{v}|{m}|{tr}': np.vstack([x[0], x[1]]) for (v, m, tr), x in elpd.items()})
print(pd.DataFrame(loo_rows).round(2).to_string())
