"""Posterior-predictive test of the lensing-to-joint shift in gamma.  The truth halo of every cluster is drawn from its own real WL+SL+X-ray posterior (NFW, or gNFW at the node nearest
the joint slope), so the mocks are conditioned on all the real data, unlike jmock.py whose pool is conditioned on WL only.  gNFW is then fitted with and without T(r), as for the real data.
flat = per-cluster posterior with flat priors; pop = the same times the fitted population (mu_M, s_M, a, sigma), i.e. the hierarchical posterior.
python shift_ppc.py <nfw|gnfw> <flat|pop> r0 r1 -> shift_ppc_<truth>_<prior>_<r0>.csv | sum"""
import sys, glob, json, time, numpy as np, pandas as pd, acc_lib as A, mf, multi_fit as MF, res_fit as R
from family_mock import shape_node, O
REAL = [json.load(open(O.parent / 'wlsl_multi/rob_base.json'))['gamma'][1], json.load(open(O / 'rfit_base.json'))['models']['gnfw']['gamma'][1]]
def run(h, seed): ch, lp, tau = mf.run_emcee(h, seed, nw=24, nsteps=1600, burn=500); return ch.reshape(-1, ch.shape[-1]).astype(float)
if __name__ == '__main__':
    if sys.argv[1] == 'sum':
        out = {}; s0 = REAL[1] - REAL[0]
        for t in ('nfw', 'gnfw'):
            for p in ('flat', 'pop'):
                f = glob.glob(str(O / f'shift_ppc_{t}_{p}_*.csv'))
                if not f: continue
                d = pd.concat(map(pd.read_csv, f)).drop_duplicates('rep'); s = d.joint - d.lens
                out[f'{t}_{p}'] = q = dict(n=len(d), lens=[d.lens.mean(), d.lens.std()], joint=[d.joint.mean(), d.joint.std()], shift=[s.mean(), s.std()], shift_min=s.min(), n_reach=int((s <= s0).sum()), z=(s0 - s.mean()) / s.std(), n_lens_reach=int((d.lens >= REAL[0]).sum()), rm2_ratio_max=(d.lens_rm2 / d.joint_rm2).max())
                print(t, p, {k: (np.round(v, 3).tolist() if isinstance(v, list) else round(float(v), 3)) for k, v in q.items()})
        print('real', np.round(REAL, 3), round(s0, 3)); json.dump(out, open(O / 'shift_ppc.json', 'w'), indent=1, default=float); sys.exit()
    import gmock
    mt, pr, r0, r1 = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); inv = A.H.inventory().set_index('cluster'); ks = shape_node(mt)
    Dt = MF.Data(sorted({'gnfw', mt})); hs = R.arrays(Dt, inv, mt, {}); G = gmock.Gen(Dt, mt, ks, hs); import resume; rows = resume.rows(O / f'shift_ppc_{mt}_{pr}_{r0}.csv'); t0 = time.time()
    if pr == 'pop':
        L = np.array([Dt.Lwl[mt][i] + Dt.sl(mt, i, 0) for i in range(Dt.N)]); h = R.HierR(mt, Dt.z, L, hs); m = dict(zip(h.names, np.median(run(h, 11), 0))); print({k: round(float(v), 3) for k, v in m.items()}, flush=True)
        GM, gy = np.asarray(mf.GM), np.asarray(mf.GY[mf.YKIND[mt]]); w = np.exp(-0.5 * ((GM[:, None] - m['muM']) / m['sM']) ** 2 - 0.5 * ((gy[None] - m['a']) / m['sig']) ** 2).ravel()
        for i in range(Dt.N): p = G.w[i][0] * w; G.w[i] = (p / p.sum(), G.w[i][1])
    for rep in resume.todo(rows, r0, r1):
        L, hx = gmock.like(Dt, 'gnfw', G.draw(np.random.default_rng([91, len(mt), rep]))); row = dict(truth=mt, prior=pr, rep=rep)
        for k, h in (('lens', mf.Hier('gnfw', Dt.z, L, False)), ('joint', R.HierR('gnfw', Dt.z, L, hx))):
            fl = run(h, 5100 + rep); g = mf.shape_mean(h.names, fl, 'gnfw'); a, u = (fl[:, h.names.index(c)] for c in ('a', 'muM')); row[k] = float(np.median(g)); row[k + '_rm2'] = float(np.median(10 ** (u / 3 - a)))
        rows.append(row); pd.DataFrame(rows).to_csv(O / f'shift_ppc_{mt}_{pr}_{r0}.csv', index=False); print(rep, round(row['lens'], 2), round(row['joint'], 2), f'{time.time() - t0:.0f}s', flush=True)
