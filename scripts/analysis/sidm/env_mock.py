"""Calibration of the quoted sigma/m limit when the halos do not follow NFW outside r1.  Third mock design: like review/sidm_cond.py (halos conditioned on the data, spherical, same noise and scatter terms), but the
truth has an outer halo of any of the five families: at a fixed true sigma/m the population of (M200, c or r_c, outer shape) of family <truth> is fitted to the real data (sidm_env.HE) and the cell of every cluster is
drawn from its own posterior under this population.  The mocks are fitted with the baseline model (NFW outside r1) like the real data, so the statistic is that of the quoted limit: P(UL <= UL_obs).
python env_mock.py pre <truth> <node of log10 sigma/m, e.g. -0.8>       population, cell weights and predictions -> cache/mock_<truth>_<node>.pkl
python env_mock.py <truth> <node> <rep0> <rep1>                        -> outputs/analysis/sidm/env/mock_<truth>_<node>_<rep0>.csv
python env_mock.py sum    -> mock_sum.json
<truth>: family, or gnfw+ / einasto+ : mean outer shape fixed at the steep end of its 95% interval, other parameters refitted.  Family nfw repeats sidm_cond.py with the same random numbers (check)."""
import sys, pathlib, json, glob, time, pickle, warnings; warnings.filterwarnings('ignore'); HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); import sidm_env as V
import numpy as np, pandas as pd, acc_lib as A, mf, lib, bcg2, multi_fit as MF, res_fit as R, sidm_fit as SF, sidm_xfit as SX, gmock, resume
O = V.OUT; W2 = np.outer(bcg2.GW, bcg2.GW).ravel(); WZ = mf.GHW / mf.GHW.sum(); assert not A.SALP, 'gmock uses the Chabrier BCG'
STEEP = dict(gnfw=97.5, einasto=2.5)                    # percentile of s0 (Einasto: a smaller alpha is steeper)


def setup(truth, x):
    """population at log10 sigma/m = x, cell weights of the clusters [M, y, outer shape] and the predictions at this sigma/m"""
    fam = truth.rstrip('+'); ks = int(np.argmin(abs(V.GSS - x))); assert abs(V.GSS[ks] - x) < 1e-6; d = V.load(fam); h = V.HE(fam, d); j = h.names.index('ls'); h.lo[j], h.hi[j] = x - 1e-4, x + 1e-4
    pop = lambda: (lambda c: c.reshape(-1, c.shape[-1]).astype(float))(SF.fit(h, 4400 + ks, nw=32, nsteps=1200, burn=500)[0]); fl = pop()
    if truth != fam: j = h.names.index('s0'); s = float(np.percentile(fl[:, j], STEEP[fam])); h.lo[j], h.hi[j] = max(h.lo[j], s - 1e-4), min(h.hi[j], s + 1e-4); fl = pop()
    H = dict(zip(h.names, np.median(fl, 0)))
    lg = lambda w: np.log(np.maximum(w, 1e-300)); wM, wy = lg(mf.pop_w(mf.GM, H['muM'], H['sM'])), lg(mf.pop_w(h.gy, H['a'], H['sig'])); ws = np.zeros(1) if h.gs is None else lg(mf.pop_w(h.gs, H['s0'], H['ss']))
    f = np.clip(np.exp(np.log(1 - H['b0']) + H['sigb'] * R.GH), .05, 1.6); w = []
    for i in range(h.N):
        l = np.where(np.isfinite(d['L'][i][..., ks]), d['L'][i][..., ks], -np.inf) + wM[:, None, None] + wy[None, :, None] + ws[None, None]
        if d['on'][i]: q = d['Q'][:, i][..., ks]; e = np.stack([-0.5 * (q[0] - 2 * u * q[1] + u * u * q[2]) + g for u, g in zip(f, R.LGW)]); m = e.max(0); l = l + m + np.log(np.exp(e - m).sum(0))
        l = np.where(np.isfinite(l), l, -np.inf); p = np.exp(l - l.max()).ravel(); w.append((p / p.sum(), l.shape))
    P = []                                                # predictions per outer shape: g_t [M, y, source z, bins], SL [M, y, scatter nodes, ..], T(r) [M, y, bins]
    for k in range(len(V.FAM[fam])):
        nm = V.name_of(fam, k); V.model(fam, k); assert all(V.is_done(V.CAC / f'{mf.F(n)}__{nm}.ok') for n in lib.sl_clusters()), nm; D = MF.Data([nm]); r = []
        for i, n in enumerate(D.names):
            sl = D.TM[nm][n][:, :, ks, 0] if i in D.multi else D.TB[nm][i][:, :, ks, 0]
            r.append((np.array(D.Dm[nm][i]['PR'][:, :, ks]), np.array(sl), np.load(A.CAC / f'{mf.F(n)}__{nm}__res.npz')['G'][:, :, ks].astype(float) if n in A.MAP else None))
        P.append(r)
    return H, w, P, ks


def draw(Dt, H, w, P, X, rng):
    """one mock sample: list per cluster of (g_t, SL data, T data or None, cell); same order of the random numbers as sidm_cond.draw"""
    out = []
    for i, n in enumerate(Dt.names):
        p, sh = w[i]; c = np.unravel_index(rng.choice(p.size, p=p), sh); PR, SL, G = P[c[2]][i]; d = Dt.Dm['sidm'][i]; pr = np.asarray(PR[c[0], c[1], rng.choice(5, p=WZ)], float)
        g = pr * (1 + mf.SIGM * rng.standard_normal()) + rng.multivariate_normal(np.zeros(len(pr)), d['C']); v = rng.choice(25, p=W2)
        if i in Dt.multi: ok, _, C = MF.datacov(MF.BYNAME[n]); sl = SL[c[0], c[1], v][ok].astype(float) + rng.multivariate_normal(np.zeros(ok.sum()), C)
        else: th, e = d['thE'][:2]; sl = max(float(SL[c[0], c[1], v]) + np.hypot(e, lib.SIG_MOD * th) * rng.standard_normal(), 0.5)
        x = None
        if i in X: b = X[i]; x = dict(b); x['a'] = rng.multivariate_normal(np.exp(np.log(1 - H['b0']) + H['sigb'] * rng.standard_normal()) * G[c[0], c[1]], b['C'])
        out.append((g, sl, x, c))
    return out


def summ():
    MOCK = dict(nfw=[(-0.8, 25)], gnfw=[(-2.0, 100), (-1.0, 200), (-0.8, 200), (-0.6, 100), (-0.4, 100)], einasto=[(-2.0, 100), (-1.0, 100), (-0.6, 100)]); from scipy.stats import beta; u = json.load(open(SF.OUTD / 'realX_base.json'))['ul95']; res = dict(obs=u); T = {}
    for f in glob.glob(str(O / 'mock_*_*_*.csv')): d = pd.read_csv(f); T.setdefault((d.family.iloc[0], float(d.truth.iloc[0])), []).append(d)
    want = {(f, round(10 ** a, 6)) for f, X in MOCK.items() for a, _ in X}; have = {(f, round(t, 6)) for f, t in T}; assert want == have, f'missing or extra sets: {sorted(want ^ have)}'
    for (fam, t), v in sorted(T.items()):
        d = pd.concat(v).drop_duplicates('rep'); r = res.setdefault(fam, dict(truth=[], n=[], k=[], P=[], P_hi95=[], cover=[], med=[], shape=[])); k = int((d.ul95 <= u).sum()); n = len(d)
        need = dict((round(10 ** a, 6), b) for a, b in MOCK[fam])[round(t, 6)]; assert n == need, f'{fam} {t:.3f}: {n} of {need} mocks'; r['truth'].append(t); r['n'].append(n); r['k'].append(k); r['P'].append(k / n); r['P_hi95'].append(float(beta.ppf(.95, k + 1, n - k)) if k < n else 1.0); r['cover'].append(float((d.ul95 >= t).mean())); r['med'].append(float(d.ul95.median())); r['shape'].append(float(d['shape'].iloc[0]))
    for fam, r in res.items():
        if fam == 'obs': continue
        P, t = r['P'], r['truth']; c = [i for i in range(len(t) - 1) if P[i] >= .05 > P[i + 1]]                        # last crossing, as sidm_cond.py
        r['limit'] = f'above {t[-1]:.3f}' if P[-1] >= .05 else float(t[c[-1]] + (.05 - P[c[-1]]) * (t[c[-1] + 1] - t[c[-1]]) / (P[c[-1] + 1] - P[c[-1]])) if c else f'below {t[0]:.3f}'; print(fam, r)      # 'below' the node near 0: this outer halo itself gives no limit as low as observed
    json.dump(res, open(O / 'mock_sum.json', 'w'), indent=1)


if __name__ == '__main__':
    if sys.argv[1] == 'sum': summ(); sys.exit()
    pk = lambda fam, x: V.CAC / f'mock_{fam}_{x:g}.pkl'; t0 = time.time()
    if sys.argv[1] == 'pre': fam, x = sys.argv[2], float(sys.argv[3]); r = setup(fam, x); pickle.dump(r, open(pk(fam, x), 'wb')); print(fam, x, {k: round(float(v), 3) for k, v in r[0].items()}, f'{time.time() - t0:.0f}s'); sys.exit()
    fam, x, r0, r1 = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); assert pk(fam, x).stat().st_mtime > (V.CAC / f'env_{fam.rstrip("+")}.npz').stat().st_mtime, 'run pre again'; H, w, P, ks = pickle.load(open(pk(fam, x), 'rb')); print({k: round(float(v), 3) for k, v in H.items()}, f'{time.time() - t0:.0f}s', flush=True)
    Dt = SF.SData('sidm'); dat = A.load(); X = {i: A.build(A.prof(dat, A.MAP[n], 0.05, 1.0)) for i, n in enumerate(Dt.names) if n in A.MAP}; assert list(Dt.names) == list(lib.sl_clusters()); f = O / f'mock_{fam}_{x:g}_{r0}.csv'; rows = resume.rows(f)
    for rep in resume.todo(rows, r0, r1):
        L, hs = gmock.like(Dt, 'sidm', draw(Dt, H, w, P, X, np.random.default_rng([101, ks, rep]))); h = SX.HSX(Dt.z, L, hs, None, 'free'); ch, tau = SF.fit(h, 1900 + rep, nw=32, nsteps=1800, burn=600); r = SF.summ(ch.reshape(-1, ch.shape[-1]), h.names)
        rows.append(dict(family=fam, truth=float(10 ** V.GSS[ks]), rep=rep, shape=float(H.get('s0', np.nan)), tau=float(np.max(tau)), **r)); pd.DataFrame(rows).to_csv(f, index=False); print(rep, round(r['ul95'], 3), round(r['med'], 3), f'{time.time() - t0:.0f}s', flush=True)
