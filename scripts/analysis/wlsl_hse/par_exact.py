"""Exact leave-one-out for clusters with Pareto k > 0.7 in par_iso_einasto.json (as slx_exact.py) -> par_exact.json"""
import json, numpy as np, acc_lib as A, mf, multi_fit as MF, res_fit as R, slx_exact as E, audit_fits as AF
m = 'einasto'; inv = A.H.inventory().set_index('cluster'); D = MF.Data([m]); L = D.C(m, 0); hs = R.arrays(D, inv, m, {}); h = R.HierR(m, D.z, L, hs); j = json.load(open(A.OUTD / 'par_iso_einasto.json')); g = np.array(json.load(open(A.OUTD / 'par_iso_gnfw.json'))['elpd_i']); el = np.array(j['elpd_i']); out = {}
for i in np.nonzero(np.array(j['k_i']) > 0.7)[0]:
    h2 = R.HierR(m, *AF.subset(L, D.z, hs, np.arange(D.N) != i)[1::-1], AF.subset(L, D.z, hs, np.arange(D.N) != i)[2]); r = [mf.run_emcee(h2, 6100 + s, nw=40, nsteps=4000, burn=1300)[::2] for s in (0, 1)]; ch = [x[0].astype(float) for x in r]
    e, d = E.exact(h, E.flat(ch), i); x = el.copy(); x[i] = e; x = x - g; out[D.names[i]] = dict(k=j['k_i'][i], psis=float(el[i]), exact=e, half_diff=d, rhat=float(mf.convergence(ch, h2.names, [v[1] for v in r]).rhat.max()), d=[float(x.sum()), float(len(x) ** .5 * x.std(ddof=1))])
json.dump(out, open(A.OUTD / 'par_exact.json', 'w'), indent=1); print(out)
