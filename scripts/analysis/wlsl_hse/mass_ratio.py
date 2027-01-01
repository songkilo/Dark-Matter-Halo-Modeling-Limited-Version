"""Hydrostatic (T(r) alone, no bias factor) over lensing (WL+SL alone) enclosed total mass at fixed radii, per cluster and averaged; gNFW, flat grid priors.
python mass_ratio.py [n mocks]  -> mass_ratio.json, mass_ratio_clusters.csv.  Mocks (gmock): one halo gives all data, true ln ratio = ln 0.85 at all radii; mean mock offset subtracted."""
import sys, json, numpy as np, pandas as pd, acc_lib as A, mf, multi_fit as MF, res_fit as R, gmock
from lib import P
from scipy.optimize import minimize
RR = np.array([0.05, 0.1, 0.2, 0.4]); m = 'gnfw'
def avg(x, s):
    """ML mean and intrinsic scatter -> mean, error, scatter"""
    f = lambda p: 0.5 * np.sum((x - p[0]) ** 2 / (s ** 2 + p[1] ** 2) + np.log(s ** 2 + p[1] ** 2)); r = min((minimize(f, [np.average(x, weights=s ** -2), t], method='Nelder-Mead') for t in (.05, .3)), key=lambda r: r.fun); w = 1 / (s ** 2 + r.x[1] ** 2); return float(r.x[0]), float(w.sum() ** -.5), float(abs(r.x[1]))
def stats(L, hs, LM):
    """per X-ray cluster: ln(M_X/M_lens) and its error at RR"""
    out = {}
    for i, lm in LM.items():
        l = L[i]; q = hs['Q'][:, i]; x = -0.5 * (q[0] - 2 * q[1] + q[2]); ok = np.isfinite(l) & np.isfinite(lm).all(-1); r = []
        for v in (l, x): w = np.where(ok, np.exp(np.where(ok, v - v[ok].max(), -1e3)), 0); w /= w.sum(); y = np.where(ok[..., None], lm, 0); a = np.einsum('ijk,ijkr->r', w, y); r.append((a, np.sqrt(np.einsum('ijk,ijkr->r', w, (y - a) ** 2))))
        out[i] = (r[1][0] - r[0][0], np.hypot(r[1][1], r[0][1]))
    return out
if __name__ == '__main__':
    nm = int(sys.argv[1]) if len(sys.argv) > 1 else 0; inv = A.H.inventory().set_index('cluster'); Dt = MF.Data([m, 'nfw']); hs = R.arrays(Dt, inv, m, {}); dat = A.load(); LM = {}; rmx = {}
    for i in np.nonzero(hs['on'])[0]:
        n = Dt.names[i]; p = A.prof(dat, A.MAP[n], 0.05, 1.0); D = A.build(p); mb = A.baryons(n, p, dict(r=RR)); M = np.full((len(mf.GM), len(mf.GY['c']), len(mf.GS[m]), 4), np.nan); rmx[n] = float(D['r'][-1])
        for a, lM in enumerate(mf.GM):
            for b, y in enumerate(mf.GY['c']):
                for c, s in enumerate(mf.GS[m]): M[a, b, c] = P.MODELS[m].mass3d(RR, P.from_M200_c(P.MODELS[m], lM, 10 ** y, s, Dt.z[i]))
        LM[i] = np.log(M + mb)
    idx = np.array(list(LM)); rel = np.array([bool(inv.loc[Dt.names[i]].relaxed) for i in idx]); G = {'all': np.ones(len(idx), bool), 'relaxed': rel, 'unrelaxed': ~rel}
    pack = lambda S: (np.array([S[i][0] for i in idx]), np.array([S[i][1] for i in idx])); x, s = pack(stats(Dt.C(m, 0), hs, LM)); res = {}
    gen = gmock.Gen(Dt, 'nfw', 0, R.arrays(Dt, inv, 'nfw', {})); mk = {g: [] for g in G}
    for k in range(nm):
        L, h = gmock.like(Dt, m, gen.draw(np.random.default_rng([91, k]))); a, b = pack(stats(L, h, LM))
        for g, w in G.items(): mk[g].append([avg(a[w, j], b[w, j])[0] for j in range(4)] + [(avg(a[w, 3], b[w, 3])[0] - avg(a[w, 0], b[w, 0])[0])])
    for g, w in G.items():
        o = [avg(x[w, j], s[w, j]) for j in range(4)]; res[g] = dict(n=int(w.sum()), ln_ratio=[v[0] for v in o], err=[v[1] for v in o], scatter=[v[2] for v in o], grad=o[3][0] - o[0][0])
        if nm: K = np.array(mk[g]); res[g].update(mock_offset=(K[:, :4].mean(0) - np.log(.85)).tolist(), mock_sd=K[:, :4].std(0, ddof=1).tolist(), corrected=(np.array(res[g]['ln_ratio']) - K[:, :4].mean(0) + np.log(.85)).tolist(), grad_mock=[float(K[:, 4].mean()), float(K[:, 4].std(ddof=1))])
        print(g, {k: (np.round(v, 2).tolist() if not isinstance(v, int) else v) for k, v in res[g].items()}, flush=True)
    pd.DataFrame(dict(cluster=[Dt.names[i] for i in idx], relaxed=rel, rmax=[rmx[Dt.names[i]] for i in idx], **{f'lnr{int(r * 1e3)}': x[:, j] for j, r in enumerate(RR)}, **{f'e{int(r * 1e3)}': s[:, j] for j, r in enumerate(RR)})).to_csv(A.OUTD / 'mass_ratio_clusters.csv', index=False)
    res['nmock'] = nm; json.dump(res, open(A.OUTD / 'mass_ratio.json', 'w'), indent=1); print('clusters with T(r) out to 400 kpc', sum(v >= .4 for v in rmx.values()), 'of', len(rmx))
