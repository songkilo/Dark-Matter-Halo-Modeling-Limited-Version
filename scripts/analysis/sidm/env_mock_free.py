"""Calibration of the sigma/m limit of the fit with a FREE outer halo (gNFW outside r1, sidm_env.HE, 12 shape nodes), i.e. the limit that does not assume NFW outside r1.
Mock samples: those of env_mock.py (same truths, cells, noise and random numbers); only the fit differs.  Statistic: Bayesian 95% limit of the free fit, as fit_gnfw.json for the real data (log-flat prior).
The likelihood arrays of the 10 mocks of a job are built one shape node at a time and kept in a file (memory); chains are shorter than for the real data (32 walkers, 1500 steps).
python env_mock_free.py <truth> <node of log10 sigma/m> <rep0> <rep1>   -> outputs/analysis/sidm/env/free_<truth>_<node>_<rep0>.csv
python env_mock_free.py real                                            -> free_real.json: real data with the short chains, five seeds (the statistic must not depend on the chain length)
python env_mock_free.py sum                                             -> free_sum.json"""
import sys, pathlib, json, glob, time, pickle, warnings; warnings.filterwarnings('ignore'); HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); import env_mock as E, sidm_env as V
import numpy as np, pandas as pd, acc_lib as A, mf, lib, multi_fit as MF, sidm_fit as SF, gmock, resume
O = V.OUT; FIT = 'gnfw'; NW, NS, BURN = 32, 1500, 500


def arrays(data, f):
    """likelihood arrays of the mocks in `data` for all shape nodes, as sidm_env.lnl(FIT, data): file-backed L [mock, N, M, y, node, s], Q [mock, 3, N, M, y, node, s]; c0 [mock, N], on"""
    L = Q = None; K = len(V.FAM[FIT]); n = len(data)
    for k in range(K):
        nm = V.name_of(FIT, k); V.model(FIT, k); assert all(V.is_done(V.CAC / f'{mf.F(c)}__{nm}.ok') for c in lib.sl_clusters()), nm; D = MF.Data([nm])
        for r, d in enumerate(data):
            l, hs = gmock.like(D, nm, d)
            if L is None: sh = l.shape; L = np.memmap(f'{f}_L', np.float64, 'w+', shape=(n,) + sh[:3] + (K,) + sh[3:]); Q = np.memmap(f'{f}_Q', np.float64, 'w+', shape=(n, 3) + sh[:3] + (K,) + sh[3:]); c0 = np.zeros((n, sh[0]))
            L[r, :, :, :, k] = l; Q[r, :, :, :, :, k] = hs['Q']; c0[r] = hs['c0'] if k == 0 else c0[r]
            assert np.allclose(c0[r], hs['c0']); on = hs['on']
        gmock._G.clear(); del D
    return L, Q, c0, on


def limit(h, seed):
    ch, tau = SF.fit(h, seed, nw=NW, nsteps=NS, burn=BURN); fl = ch.reshape(-1, ch.shape[-1]).astype(float); return dict(SF.summ(fl, h.names), tau=float(np.max(tau)), shape=float(np.median(V.shape_mean(h.names, fl, h.gs))))


def summ():
    FREE = {'gnfw': [(-1.0, 100), (-0.8, 100), (-0.6, 200), (-0.4, 100)], 'einasto': [(-0.6, 100)], 'gnfw+': [(-0.4, 100)]}; from scipy.stats import beta; rl = json.load(open(O / 'free_real.json')); u = float(np.median(rl['ul95'])); res = dict(obs=u, obs_long=rl['long'])      # rule fixed before the mocks were run: median of five chains as short as those of the mocks
    for fam, X in FREE.items():
        r = res[fam] = dict(truth=[], n=[], k=[], P=[], P_hi95=[], cover=[], med=[], shape_true=[], shape_med=[])
        for x, need in sorted(X):
            d = pd.concat([pd.read_csv(f) for f in glob.glob(str(O / f'free_{fam}_{x:g}_*.csv'))]).drop_duplicates('rep'); n = len(d); assert n == need, f'{fam} {x}: {n} of {need} mocks'; k = int((d.ul95 <= u).sum()); t = float(d.truth.iloc[0])
            for a, b in dict(truth=t, n=n, k=k, P=k / n, P_hi95=float(beta.ppf(.95, k + 1, n - k)) if k < n else 1.0, cover=float((d.ul95 >= t).mean()), med=float(d.ul95.median()), shape_true=float(d.s0_true.iloc[0]), shape_med=float(d['shape'].median())).items(): r[a].append(b)
        P, t = r['P'], r['truth']; c = [i for i in range(len(t) - 1) if P[i] >= .05 > P[i + 1]]
        r['limit'] = f'above {t[-1]:.3f}' if P[-1] >= .05 else float(t[c[-1]] + (.05 - P[c[-1]]) * (t[c[-1] + 1] - t[c[-1]]) / (P[c[-1] + 1] - P[c[-1]])) if c else f'below {t[0]:.3f}'; print(fam, r)
    json.dump(res, open(O / 'free_sum.json', 'w'), indent=1)


if __name__ == '__main__':
    if sys.argv[1] == 'sum': summ(); sys.exit()
    t0 = time.time()
    if sys.argv[1] == 'real':
        h = V.HE(FIT, V.load(FIT)); r = [limit(h, 1900 + s) for s in range(5)]; json.dump(dict(long=json.load(open(O / 'fit_gnfw.json'))['ul95'], ul95=[x['ul95'] for x in r], tau=[x['tau'] for x in r], secs=time.time() - t0), open(O / 'free_real.json', 'w'), indent=1); print([round(x['ul95'], 4) for x in r], [round(x['tau']) for x in r], f'{time.time() - t0:.0f}s'); sys.exit()
    fam, x, r0, r1 = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); pk = V.CAC / f'mock_{fam}_{x:g}.pkl'; assert pk.stat().st_mtime > (V.CAC / f'env_{fam.rstrip("+")}.npz').stat().st_mtime, 'run env_mock.py pre again'
    f = O / f'free_{fam}_{x:g}_{r0}.csv'; rows = resume.rows(f); todo = resume.todo(rows, r0, r1)
    if not todo: sys.exit()
    H, w, P, ks = pickle.load(open(pk, 'rb')); Dt = SF.SData('sidm'); dat = A.load(); X = {i: A.build(A.prof(dat, A.MAP[n], 0.05, 1.0)) for i, n in enumerate(Dt.names) if n in A.MAP}; assert list(Dt.names) == list(lib.sl_clusters())
    data = [E.draw(Dt, H, w, P, X, np.random.default_rng([101, ks, rep])) for rep in todo]; z = Dt.z; del Dt, P, w; tmp = V.CAC / f'tmp_{fam}_{x:g}_{r0}'; L, Q, c0, on = arrays(data, tmp); print(f'arrays {time.time() - t0:.0f}s', flush=True)
    for i, rep in enumerate(todo):
        h = V.HE(FIT, dict(L=np.asarray(L[i]), Q=np.asarray(Q[i]), c0=c0[i], on=on, z=z)); r = limit(h, 1900 + rep); rows.append(dict(family=fam, truth=float(10 ** V.GSS[ks]), rep=rep, s0_true=float(H.get('s0', np.nan)), **r)); pd.DataFrame(rows).to_csv(f, index=False); print(rep, round(r['ul95'], 3), round(r['shape'], 2), round(r['tau']), f'{time.time() - t0:.0f}s', flush=True); del h
    del L, Q
    for e in 'LQ': pathlib.Path(f'{tmp}_{e}').unlink(missing_ok=True)
