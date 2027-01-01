"""Joint WL+SL+X-ray fit with a TOTAL-mass profile (tot_lib: no baryon terms); same settings as slx_fit.py base.  python tot_fit.py <model> [wlsl] | sum"""
import sys, json, numpy as np, acc_lib as A, mf, multi_fit as MF, res_fit as R, hse_fit as F
O = A.OUTD
if __name__ == '__main__':
    m = sys.argv[1]
    if m != 'sum':
        import tot_lib; tot_lib.use(); w = len(sys.argv) > 2; Dt = MF.Data([m]); inv = A.H.inventory().set_index('cluster'); L = Dt.C(m, 0); hs = R.arrays(Dt, inv, m, {})
        if w: h = mf.Hier(m, Dt.z, L, False); X = [(m, s) + mf.run_emcee(h, 6100 + s, nw=40, nsteps=4000, burn=1300)[::2] for s in (0, 1)]
        else: h = R.HierR(m, Dt.z, L, hs); X = [R.job(m, Dt.z, L, hs, {}, s, 4000, 1300) for s in (0, 1)]
        ch = [x[2].astype(float) for x in X]; cv = mf.convergence(ch, h.names, [x[3] for x in X]); fl = np.concatenate([x.reshape(-1, x.shape[-1]) for x in ch]); el, pk, _ = mf.loo_pointwise(h, fl)
        o = dict(model=m, names=list(Dt.names), elpd_i=[float(x) for x in el], k_i=[float(x) for x in pk], rhat=float(cv.rhat.max()), **F.popstats(m, h.names, fl, float(np.median(Dt.z)))); json.dump(o, open(O / f'rfit_total{"_wlsl" if w else ""}_{m}.json', 'w'), indent=1); print(m, w, round(sum(el), 2), o.get('gamma'), o['rm2'], 'rhat', round(o['rhat'], 3), 'kmax', round(max(pk), 2), flush=True)
    else:
        T = {k: json.load(open(O / f'rfit_total_{k}.json')) for k in ('gnfw', 'nfw', 'beta', 'burkert')}; I = {k: json.load(open(O / f'rfit_slx_base_{k}.json')) for k in ('gnfw', 'beta', 'burkert')}; g = np.array(T['gnfw']['elpd_i']); out = {}
        d = lambda x: [float(x.sum()), float(len(x) ** .5 * x.std(ddof=1))]
        for k in ('nfw', 'beta', 'burkert'): out[k] = d(np.array(T[k]['elpd_i']) - g)
        out.update(gamma_tot=T['gnfw']['gamma'], gamma_dm=I['gnfw']['gamma'], rm2_tot=T['gnfw']['rm2'], rm2_dm=I['gnfw']['rm2'], P_tot_gt1=T['gnfw']['P_g_gt1'], iso_minus_tot=d(np.array(I['gnfw']['elpd_i']) - g), rhat=max(x['rhat'] for x in T.values()), kmax=max(max(x['k_i']) for x in T.values())); json.dump(out, open(O / 'total_summary.json', 'w'), indent=1); print(json.dumps(out))
