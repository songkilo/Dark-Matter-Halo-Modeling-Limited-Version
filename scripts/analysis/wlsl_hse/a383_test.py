"""Influence of Abell 383 on the SIDM limit, compared with mocks. The design was fixed before running.
python a383_test.py mock <sigma_over_m> <rep0> <rep1>   (never resumed: RERUN is cleared, because the per-cluster limits are kept in memory) baseline mocks of sidm/mock_tri_x.py refitted, UL95 without each cluster from importance weights 1/L_i
python a383_test.py real                                same estimator on the real data (check against the exact refits of sidm_jack.py)
python a383_test.py fit <variant>                       full refits: A383 SL from one lens model (glee, lensperfect, ...), noSL or noX
python a383_test.py joint <variant> <model>             joint WL+SL+X-ray fit of one family (settings of slx_fit.py); model 'core' = common core radius (core_fit.py common)
python a383_test.py sum
-> outputs/analysis/sidm/a383/"""
import sys, json, runpy, numpy as np, acc_lib as A
S = A.ROOT / 'scripts/analysis'; sys.path.insert(0, str(S / 'robustness')); sys.path.insert(0, str(S / 'sidm'))
import sidm_fit as SF
O = A.ROOT / 'outputs/analysis/sidm/a383'; O.mkdir(exist_ok=True); N383 = 'Abell 383'
def loo_ul(h, flat, nd=2000):
    """UL95 of sigma/m for all clusters and without each one: weights 1/L_i, truncated at sqrt(S) times their mean (Ionides 2008)"""
    t = flat[np.random.default_rng(0).choice(len(flat), nd, replace=False)].astype(float); ll = np.array([h.per_cluster(x) for x in t]); s = 10 ** t[:, h.names.index('ls')]; o = np.argsort(s)
    def ul(w): c = np.cumsum(w[o]); return float(np.interp(.95, c / c[-1], s[o]))
    out = [ul(np.ones(nd))]
    for i in range(h.N): w = np.exp(ll[:, i].min() - ll[:, i]); w = np.minimum(w, w.mean() * nd ** .5); out.append(ul(w))
    return out
def patch_sl(v):
    import multi_fit as MF
    sl0 = MF.Data.sl; T = MF.BYNAME[N383]['teams']; assert v in ('noSL', 'noX', *T)
    def sl(self, m, i, im, **kw):
        if self.names[i] != N383 or v == 'noX': return sl0(self, m, i, im, **kw)
        if v == 'noSL': return np.zeros_like(sl0(self, m, i, im, **kw))
        return sl0(self, m, i, im, **kw, dvec=np.array(T[v])[MF.datacov(MF.BYNAME[N383])[0]])
    MF.Data.sl = sl
if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'mock':
        sm, r0, r1 = float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); fit = SF.fit; SF.OUTD = O; rows = []
        def fit2(h, seed, **k):
            ch, tau = fit(h, seed, **k); rows.append(dict(truth=sm, rep=seed - 1900, ul=loo_ul(h, ch.reshape(-1, ch.shape[-1])))); json.dump(rows, open(O / f'loo_{sm:g}_{r0}_{r1}.json', 'w')); return ch, tau
        SF.fit = fit2; __import__('os').environ['RERUN'] = ''; sys.argv = ['mock_tri_x.py', *sys.argv[2:5]]; runpy.run_path(str(S / 'sidm/mock_tri_x.py'), run_name='__main__')
    elif c == 'real':
        import sidm_xfit as SX
        D = SF.SData('sidm'); h = SX.HSX(D.z, D.C('sidm', 0), SX.sidm_arrays(D, A.H.inventory().set_index('cluster'), {}), None, 'free'); ch, _ = SF.fit(h, 5100, nw=40, nsteps=3000, burn=1050)
        json.dump(dict(names=list(D.names), ul=loo_ul(h, ch.reshape(-1, ch.shape[-1]))), open(O / 'loo_real.json', 'w'), indent=1)
    elif c == 'fit':
        import audit_fits as AF, sidm_xfit as SX
        v = sys.argv[2]; AF.OUT = O; ar0 = SX.sidm_arrays; patch_sl(v)
        def arrays(D, inv, o):
            hs = ar0(D, inv, o)
            if v == 'noX': i = list(D.names).index(N383); hs['on'][i] = False; hs['c0'][i] = 0; hs['Q'][:, i] = 0
            return hs
        SX.sidm_arrays = arrays; AF.sidm_task(v)
    elif c == 'joint':
        import mf, multi_fit as MF, res_fit as R, hse_fit as F
        v, m = sys.argv[2:4]; assert v != 'noX'; patch_sl(v); inv = A.H.inventory().set_index('cluster')
        if m == 'core':
            import core_lib as CL, core_fit as CF, sidm_xfit as SX
            Dt = CL.fine(MF.Data(['cnfw'])); h = SX.HSX(Dt.z, Dt.C('cnfw', 0), R.arrays(Dt, inv, 'cnfw', dict(fine=CL.FINE)), None, 'free'); X = [SF.fit(h, 5100 + s, nw=40, nsteps=3000, burn=1050) for s in (0, 1)]; ch, tau = [x[0].astype(float) for x in X], [x[1] for x in X]
        else:
            Dt = MF.Data([m]); L = Dt.C(m, 0); hs = R.arrays(Dt, inv, m, {}); h = R.HierR(m, Dt.z, L, hs); X = [R.job(m, Dt.z, L, hs, {}, s, 4000, 1300) for s in (0, 1)]; ch, tau = [x[2].astype(float) for x in X], [x[3] for x in X]
        cv = mf.convergence(ch, h.names, tau); fl = np.concatenate([x.reshape(-1, x.shape[-1]) for x in ch]); el, pk, _ = mf.loo_pointwise(h, fl)
        o = dict(variant=v, model=m, rhat=float(cv.rhat.max()), elpd_i=[float(x) for x in el], k_i=[float(x) for x in pk], **(CF.summ(fl, h.names) if m == 'core' else F.popstats(m, h.names, fl, float(np.median(Dt.z))))); json.dump(o, open(O / f'joint_{v}_{m}.json', 'w'), indent=1)
    else:
        r = json.load(open(O / 'loo_real.json')); ex = json.load(open(A.ROOT / 'outputs/analysis/robustness/sjack_summary.json')); n = r['names']; u = np.array(r['ul']); q = u[1:] / u[0]
        e = np.array([ex['ul95'][x] for x in n]) / ex['base']; print('real: weights vs exact refits, max |diff| %.3f; A383 %.2f vs %.2f' % (abs(q - e).max(), q[n.index(N383)], e[n.index(N383)])); out = dict(real_exact=e.max(), real_weights=q.max(), mocks={})
        M = [x for f in O.glob('loo_*_*_*.json') for x in json.load(open(f))]; j = n.index(N383)
        for s in sorted({x['truth'] for x in M}) + ['all']:
            U = np.array([x['ul'] for x in M if s in ('all', x['truth'])]); Q = U[:, 1:] / U[:, :1]; m = Q.max(1); k = int((m >= q.max()).sum()); top = np.bincount(Q.argmax(1), minlength=len(n))
            out['mocks'][str(s)] = dict(n=len(m), n_ge=k, p=(k + 1) / (len(m) + 1), median=float(np.median(m)), p90=float(np.percentile(m, 90)), A383_top=int(top[j]), A383_ge=int((Q[:, j] >= q[j]).sum()), top={n[a]: int(top[a]) for a in np.argsort(-top)[:4]}); print(s, out['mocks'][str(s)])
        for v in ('lensperfect', 'zitrin_ltm'):
            G = {m: json.load(open(O / f'joint_{v}_{m}.json')) for m in ('gnfw', 'beta', 'burkert', 'core')}; g = np.array(G['gnfw']['elpd_i']); d = lambda m: (lambda x: [float(x.sum()), float(len(x) ** .5 * x.std(ddof=1))])(np.array(G[m]['elpd_i']) - g)
            out[v] = dict(gamma=G['gnfw']['gamma'], beta=d('beta'), burkert=d('burkert'), core=G['core']['ul95_linprior'], rhat=max(x['rhat'] for x in G.values()), k=max(max(x['k_i']) for x in G.values())); print(v, out[v])
        out['fits'] = {f.stem[:-5]: json.load(open(f))['ul95'] for f in O.glob('*_sidm.json')}; print(out['fits']); json.dump(out, open(O / 'summary.json', 'w'), indent=1)
