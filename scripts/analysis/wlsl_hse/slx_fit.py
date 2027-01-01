"""Joint WL+SL+X-ray fit of one family with the extra SL variants of wlsl_multi/sl_extra.py (20 clusters, same settings as projcell.py fit).
python slx_fit.py <base|M|D|MD> <model> -> rfit_slx_<variant>_<model>.json (pointwise ELPD)"""
import sys, json, numpy as np, acc_lib as A, mf, multi_fit as MF, res_fit as R, hse_fit as F, sl_extra
v, m = sys.argv[1:3]
if v != 'base': MF.NOEXTRA = 'M' not in v; sl_extra.patch(MF, ('Abell 1201', 'Abell 963') if 'D' in v else ())
Dt = MF.Data([m]); inv = A.H.inventory().set_index('cluster'); L = Dt.C(m, int(A.SALP)); hs = R.arrays(Dt, inv, m, {}); h = R.HierR(m, Dt.z, L, hs); X = [R.job(m, Dt.z, L, hs, {}, s, 4000, 1300) for s in (0, 1)]
ch = [x[2].astype(float) for x in X]; cv = mf.convergence(ch, h.names, [x[3] for x in X]); fl = np.concatenate([x.reshape(-1, x.shape[-1]) for x in ch]); el, pk, _ = mf.loo_pointwise(h, fl)
o = dict(variant=v, model=m, names=list(Dt.names), elpd_i=[float(x) for x in el], k_i=[float(x) for x in pk], rhat=float(cv.rhat.max()), **F.popstats(m, h.names, fl, float(np.median(Dt.z)))); json.dump(o, open(A.OUTD / f'rfit_slx_{v}_{m}.json', 'w'), indent=1); print(v, m, round(sum(el), 2), o.get('gamma'), 'rhat', round(o['rhat'], 3), 'kmax', round(max(pk), 2), flush=True)
