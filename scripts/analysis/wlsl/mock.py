"""Mock power: truth in {nfw,einasto,burkert,beta}; 20 SL clusters (real z, cov, theta_E errors); fit 5 models in 3 conditions
(WL, WL+SL naive [quoted err, central baryons], WL+SL sys [10% model err + BCG-mass 0.3 dex + LOS kappa 0.04 marginalised]).
Truth theta_E generated WITH systematics (random variant node). python mock.py <truth> <rep0> <rep1> [nsteps]"""
import os, sys, warnings, time; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent)); warnings.filterwarnings('ignore')
import lib, numpy as np, pandas as pd, mf
truth, r0, r1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); NS = int(sys.argv[4]) if len(sys.argv) > 4 else 1200
names = lib.sl_clusters(); N = len(names)
Dm = {m: [lib.load(n, m) for n in names] for m in lib.MODELS}; z = np.array([float(Dm['nfw'][i]['z']) for i in range(N)])
ts = np.load(mf.OUT / f'samples_{truth}.npz', allow_pickle=True); cn = list(ts['clusters']); S = ts['samples']
gy = mf.GY[mf.YKIND[truth]]; gs = mf.GS.get(truth)
rows = []
for rep in range(r0, r1):
    rng = np.random.default_rng(10000 * (1 + lib.MODELS.index(truth)) + rep)
    gdat, thobs, therr = [], [], []
    for i, n in enumerate(names):
        for _ in range(50):
            M, y, s = S[cn.index(n), rng.integers(S.shape[1])]
            iM, iy = np.argmin(abs(mf.GM - M)), np.argmin(abs(gy - y)); is_ = np.argmin(abs(gs - s)) if gs is not None else 0
            D = Dm[truth][i]; pr = D['PR'][iM, iy, is_, 2]
            v = rng.choice(25, p=lib.WV); th_true = float(D['TH'][iM, iy, is_, v]); e = float(D['thE'][1]); th0 = float(D['thE'][0])
            if np.all(np.isfinite(pr)) and th_true > 0: break
        g = pr.astype(float) * (1 + 0.055 * rng.standard_normal()) + rng.multivariate_normal(np.zeros(len(pr)), D['C'])
        # observed theta_E: truth + error; real-data errors (e) are the quoted ones, plus 10% model scatter
        thobs.append(th_true + np.sqrt(e ** 2 + (lib.SIG_MOD * th_true) ** 2) * rng.standard_normal()); gdat.append(g); therr.append(e)
    Lwl = {m: np.array([lib.wl_loglike(Dm[m][i], gdat[i]) for i in range(N)]) for m in lib.MODELS}
    Lnv = {m: Lwl[m] + np.array([lib.sl_loglike(Dm[m][i], thobs[i], therr[i], False) for i in range(N)]) for m in lib.MODELS}
    Lsy = {m: Lwl[m] + np.array([lib.sl_loglike(Dm[m][i], thobs[i], therr[i], True) for i in range(N)]) for m in lib.MODELS}
    for cond, Ls in [c for c in (('WL', Lwl), ('WL+SL naive', Lnv), ('WL+SL sys', Lsy)) if c[0] in os.environ.get('MOCK_CONDS', 'WL,WL+SL naive,WL+SL sys').split(',')]:
        t0 = time.time(); res = lib.loo_compare(Ls, z, nsteps=NS, burn=NS // 3, seed=rep); best, tot, d, se, dec = lib.rule(res)
        row = dict(truth=truth, rep=rep, cond=cond, best=best, secs=time.time() - t0, kmax=max(res[m][1].max() for m in res))
        for m in lib.MODELS: row[f'd_{m}'] = d[m]; row[f'se_{m}'] = se[m]; row[f'dec_{m}'] = dec[m]
        rows.append(row); print(truth, rep, cond, best, {m: round(d[m], 1) for m in d}, f'{row["secs"]:.0f}s', flush=True)
    pd.DataFrame(rows).to_csv(lib.OUT / f'mock_{truth}_{r0}_{r1}{os.environ.get("MOCK_TAG", "")}.csv', index=False)
