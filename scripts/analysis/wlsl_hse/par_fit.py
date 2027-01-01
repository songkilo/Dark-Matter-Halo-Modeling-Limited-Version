"""Population parameters of all five families for the isolated DM and for the total mass (tot_lib), same joint WL+SL+X-ray fit (seeds and lengths of slx_fit.py / tot_fit.py).
python par_fit.py <iso|tot> <model>  -> par_<kind>_<model>.json"""
import sys, json, numpy as np, acc_lib as A, mf, multi_fit as MF, res_fit as R, hse_fit as F
if __name__ == '__main__':
    kind, m = sys.argv[1:3]
    if kind == 'tot': import tot_lib; tot_lib.use()
    Dt = MF.Data([m]); inv = A.H.inventory().set_index('cluster'); L = Dt.C(m, 0); hs = R.arrays(Dt, inv, m, {}); h = R.HierR(m, Dt.z, L, hs); X = [R.job(m, Dt.z, L, hs, {}, s, 4000, 1300) for s in (0, 1)]
    ch = [x[2].astype(float) for x in X]; cv = mf.convergence(ch, h.names, [x[3] for x in X]); fl = np.concatenate([x.reshape(-1, x.shape[-1]) for x in ch]); el, pk, _ = mf.loo_pointwise(h, fl); q = lambda n: [float(v) for v in np.percentile(fl[:, h.names.index(n)], [16, 50, 84])]
    o = dict(kind=kind, model=m, names=list(Dt.names), elpd_i=[float(x) for x in el], k_i=[float(x) for x in pk], rhat=float(cv.rhat.max()), pars={n: q(n) for n in h.names}, **F.popstats(m, h.names, fl, float(np.median(Dt.z)))); json.dump(o, open(A.OUTD / f'par_{kind}_{m}.json', 'w'), indent=1); print(kind, m, 'elpd %.2f' % sum(el), {k: np.round(v, 3).tolist() for k, v in o['pars'].items() if k in ('muM', 's0', 'b0')}, 'rm2', np.round(o['rm2']).tolist(), 'rhat %.3f kmax %.2f' % (o['rhat'], max(pk)), flush=True)
