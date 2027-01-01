"""Exact leave-one-out for the clusters with Pareto k > 0.7 in the A2390 (variant M) fits: refit without the cluster, then
elpd_i = ln < p(y_i | theta) > over the draws of that fit.  python slx_exact.py <beta|sidm> -> outputs/analysis/wlsl_hse/slx_exact_<model>.json"""
import sys, json, numpy as np, acc_lib as A, mf, multi_fit as MF, res_fit as R, sl_extra
from scipy.special import logsumexp
sys.path.insert(0, str(A.ROOT / 'scripts/analysis/robustness')); sys.path.insert(0, str(A.ROOT / 'scripts/analysis/sidm'))
import audit_fits as AF
flat = lambda ch: np.concatenate([c.reshape(-1, c.shape[-1]) for c in ch])
def exact(hf, fl, i, nd=4000):
    v = np.concatenate([[hf.per_cluster(t)[i] for t in fl[np.random.default_rng(s).choice(len(fl), nd // 2, replace=False)]] for s in (0, 1)])
    e = lambda x: float(logsumexp(x) - np.log(len(x))); return e(v), abs(e(v[:nd // 2]) - e(v[nd // 2:]))
if __name__ == '__main__':
    m = sys.argv[1]; sl_extra.patch(MF); inv = A.H.inventory().set_index('cluster'); out = {}
    if m == 'sidm':
        import sidm_fit as SF, sidm_xfit as SX
        i0 = SF.SData.__init__; T = np.load(sl_extra.X / 'A2390__sidm__m.npz')['TH']
        def init(self, nm='sidm'): i0(self, nm); self.TM[nm]['A2390'] = T
        SF.SData.__init__ = init; D = SF.SData('sidm'); assert 'A2390' in D.TM['sidm']; L = D.C('sidm', 0); hs = SX.sidm_arrays(D, inv, {}); mk = lambda L, z, hs: SX.HSX(z, L, hs, None, 'free'); run = lambda h: [SF.fit(h, 5100 + s, nw=40, nsteps=3000, burn=1050) for s in (0, 1)]
        h = mk(L, D.z, hs); r = run(h); el, pk, _ = mf.loo_pointwise(h, flat([x[0].astype(float) for x in r]), ndraw=600)
    else:
        D = MF.Data([m]); L = D.C(m, int(A.SALP)); hs = R.arrays(D, inv, m, {}); mk = lambda L, z, hs: R.HierR(m, z, L, hs); h = mk(L, D.z, hs)
        run = lambda q: [mf.run_emcee(q, 6100 + s, nw=40, nsteps=4000, burn=1300)[::2] for s in (0, 1)]
        j = json.load(open(A.OUTD / f'rfit_slx_M_{m}.json')); assert j['names'] == list(D.names); el, pk = np.array(j['elpd_i']), np.array(j['k_i'])
    for i in np.nonzero(pk > 0.7)[0]:
        keep = np.arange(D.N) != i; h2 = mk(*AF.subset(L, D.z, hs, keep)); r = run(h2); ch = [x[0].astype(float) for x in r]; cv = mf.convergence(ch, h2.names, [x[1] for x in r]); fl = flat(ch); assert h2.names == h.names
        e, d = exact(h, fl, i); q = dict(k=float(pk[i]), psis=float(el[i]), exact=e, half_diff=d, rhat=float(cv.rhat.max()))
        if m == 'sidm': q['ul95_without'] = SF.summ(fl, h2.names)['ul95']
        else:
            g = json.load(open(A.OUTD / 'rfit_slx_M_gnfw.json')); el2 = el.copy(); el2[i] = e; x = el2 - np.array(g['elpd_i']); q['delpd_exact'] = [float(x.sum()), float(len(x) ** .5 * x.std(ddof=1))]
        out[D.names[i]] = q; print(m, D.names[i], q, flush=True)
    json.dump(out, open(A.OUTD / f'slx_exact_{m}.json', 'w'), indent=1); print('kmax', pk.max())
