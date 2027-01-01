"""Core-size limit: cored NFW (core_lib) in the joint WL+SL+X-ray fit of the 20 clusters, isolated DM.
python core_fit.py common [r100|noX|M|salp]  common r_core -> core_common[_...].json; M = A2390 with the five-radius model of sl_extra.py; salp needs env SALP=1 (Salpeter BCG in SL and HSE)
python core_fit.py scatter            population N(s0, ss) of log r_core -> core_scatter.json
python core_fit.py mock <r_core kpc, 0 = NFW> <rep0> <rep1>  -> core_mock_<r>_<rep0>.csv"""
import sys, json, numpy as np, pandas as pd, acc_lib as A, core_lib as CL, mf, lib, multi_fit as MF, res_fit as R, sidm_fit as SF, sidm_xfit as SX
assert np.allclose(SF.GSS, CL.GS_C); O = A.OUTD; U = 10 ** CL.S0; flat = lambda ch: np.concatenate([c.reshape(-1, c.shape[-1]) for c in ch])
def summ(fl, names): s = SF.summ(fl, names); return {k: (v * U if k != 'ls_med' else v + CL.S0) for k, v in s.items()}
if __name__ == '__main__':
    job = sys.argv[1]; inv = A.H.inventory().set_index('cluster')
    if job in ('common', 'scatter'):
        o = sys.argv[2] if len(sys.argv) > 2 else ''; assert (o == 'salp') == bool(A.SALP)
        if o == 'M':
            import sl_extra, multi_pre as MP; r = next(iter(json.load(open(sl_extra.X / 'kdata_extra.json')).values())); MP.CAC = sl_extra.X; MP.pre(r['name'], 'cnfw', np.array(r['R_kpc']) / 1000.); sl_extra.patch(MF)
        if o == 'salp':
            import res_pre; [res_pre.cube(n, A.MAP[n], 'cnfw', False) for n in lib.sl_clusters() if n in A.MAP]
        Dt = MF.Data(['cnfw']); assert (len(Dt.multi) == 11) == (o == 'M'); CL.fine(Dt); L = Dt.C('cnfw', int(A.SALP)); hs = R.arrays(Dt, inv, 'cnfw', dict(fine=CL.FINE, **(dict(rmin=0.1) if o == 'r100' else {})))
        if job == 'common':
            h = SF.HS(Dt.z, L) if o == 'noX' else SX.HSX(Dt.z, L, hs, None, 'free'); r = [SF.fit(h, 5100 + s, nw=40, nsteps=3000, burn=1050) for s in (0, 1)]
        else: h = R.HierR('cnfw', Dt.z, L, hs); r = [mf.run_emcee(h, 5100 + s, nw=40, nsteps=4000, burn=1300)[::2] for s in (0, 1)]
        ch = [x[0].astype(float) for x in r]; cv = mf.convergence(ch, h.names, [x[1] for x in r]); fl = flat(ch); el, pk, _ = mf.loo_pointwise(h, fl)
        q = dict(names=list(Dt.names), rhat=float(cv.rhat.max()), elpd_i=[float(x) for x in el], k_i=[float(x) for x in pk])
        if job == 'common': q.update(summ(fl, h.names))
        else:
            s0, ss = fl[:, h.names.index('s0')] + CL.S0, fl[:, h.names.index('ss')]; q.update(rc_med=[float(x) for x in 10 ** np.percentile(s0, [5, 16, 50, 84, 95])], ss=[float(x) for x in np.percentile(ss, [16, 50, 84])])
        json.dump(q, open(O / f'core_{job}{"_" + o if o else ""}.json', 'w'), indent=1); print(job, o, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in q.items() if k not in ('names', 'elpd_i', 'k_i')}, 'elpd %.2f kmax %.2f' % (sum(el), max(pk)), flush=True)
    else:
        import gmock
        rc, r0, r1 = float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); mt = 'nfw' if rc == 0 else 'cnfw'; ks = 0 if rc == 0 else int(np.argmin(abs(10 ** (CL.GS_C + CL.S0) - rc))); rt = 0.0 if rc == 0 else float(10 ** (CL.GS_C[ks] + CL.S0))
        Dt = MF.Data(['cnfw', mt] if mt != 'cnfw' else ['cnfw']); G = gmock.Gen(Dt, mt, ks, R.arrays(Dt, inv, mt, {})); DF = CL.fit_data(); import resume; rows = resume.rows(O / f'core_mock_{int(rc)}_{r0}.csv')
        for rep in resume.todo(rows, r0, r1):
            L, hs = gmock.like(DF, 'cnfw', G.draw(np.random.default_rng([77, int(rc), rep]))); h = SX.HSX(Dt.z, L, hs, None, 'free'); ch, tau = SF.fit(h, 900 + rep, nw=24, nsteps=1500, burn=500); s = summ(flat([ch.astype(float)]), h.names); rows.append(dict(truth=rt, rep=rep, tau=float(np.max(tau)), **s)); print(rt, rep, {k: round(v, 1) for k, v in s.items()}, flush=True)
            pd.DataFrame(rows).to_csv(O / f'core_mock_{int(rc)}_{r0}.csv', index=False)
