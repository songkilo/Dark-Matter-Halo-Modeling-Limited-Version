"""Mock validation of the resolved T(r) forward-model estimator. python res_mock.py <truth nfw|g14> <mode joint|xonly> <rmin> <rep0> <rep1>
Truth halos per cluster drawn from WL+SL(+population) posterior of the truth model (g14 -> gNFW grid node 1.35); ACCEPT T(r) regenerated as a ~ N(f_i G[truth], C) (same bins, covariance, T_out prior as real), f_i ln-normal(ln 0.85, 0.15).
Refit gNFW (1 chain, 24 walkers x 1500 steps). WL+SL real likelihood grids kept in 'joint' mode."""
import sys, warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, acc_lib as A, mf, lib, multi_fit as MF, res_fit as R, hse_fit as F
truth, mode, rmin, r0, r1 = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]); tag = f'{truth}_{mode}_r{rmin:g}_{r0}_{r1}'
Dt = MF.Data(['nfw', 'gnfw']); inv = A.H.inventory().set_index('cluster'); GM = mf.GM; gy = mf.GY['c']; dat = A.load(); tm = 'nfw' if truth == 'nfw' else 'gnfw'
Lt = Dt.C(tm, 0); Lg = Dt.C('gnfw', 0); ish = int(np.argmin(abs(mf.GS['gnfw'] - 1.35))); hyp = None
h0 = mf.Hier(tm, Dt.z, Lt, False); ch, lp, tau = mf.run_emcee(h0, 5, nw=40, nsteps=2500, burn=800); hy = dict(zip(h0.names, np.median(ch.reshape(-1, ch.shape[-1]), 0))); print('truth-model WL+SL hyper', {k: round(float(v), 2) for k, v in hy.items()}, flush=True)
Lm = Lt[..., 0] if tm == 'nfw' else Lt[..., ish]; D = {}; W = {}; Gt = {}
for i, n in enumerate(Dt.names):
    if n not in A.MAP: continue
    p = A.prof(dat, A.MAP[n], 0.05, 1.0); D[i] = A.build(p); Gt[i] = np.load(A.CAC / f'{mf.F(n)}__{tm}__res.npz')['G'].astype(float)
    pri = np.exp(-0.5 * ((GM[:, None] - hy['muM']) / hy['sM']) ** 2 - 0.5 * ((gy[None] - hy['a']) / hy['sig']) ** 2); lw = Lm[i] - np.nanmax(Lm[i][np.isfinite(Lm[i])]); w = np.exp(np.where(np.isfinite(lw), lw, -1e9)) * pri; W[i] = w.ravel() / w.sum()
hs_shape = Gt[next(iter(Gt))].shape[:3]; import resume; rows = resume.rows(A.OUTD / f'rmock_{tag}.csv')
for rep in resume.todo(rows, r0, r1):
    rng = np.random.default_rng(3000 + rep); N = Dt.N; Q = np.zeros((3, N) + Lg.shape[1:]); c0 = np.zeros(N); on = np.zeros(N, bool); Gg = {}
    for i in D:
        iM, iy = np.unravel_index(rng.choice(W[i].size, p=W[i]), (len(GM), len(gy))); G = Gt[i][iM, iy, 0 if tm == 'nfw' else ish]; f = np.exp(rng.normal(np.log(0.85), 0.15))
        a = rng.multivariate_normal(f * G, D[i]['C']); d = dict(D[i]); d['a'] = a; sel = d['r'] >= rmin - 1e-9
        Gc = np.load(A.CAC / f'{mf.F(Dt.names[i])}__gnfw__res.npz')['G'].astype(float); Q[0, i], Q[1, i], Q[2, i], c0[i] = R.quad(d, Gc, sel); on[i] = True
    hs = dict(Q=Q, c0=c0, on=on); L = Lg if mode == 'joint' else np.where(np.isfinite(Lg), 0.0, -np.inf)
    h = R.HierR('gnfw', Dt.z, L, hs); ch, lp, tau = mf.run_emcee(h, 800 + rep, nw=24, nsteps=1500, burn=500); flat = ch.reshape(-1, ch.shape[-1]).astype(float); ps = F.popstats('gnfw', h.names, flat, float(np.median(Dt.z)))
    rows.append(dict(rep=rep, g16=ps['gamma'][0], gam=ps['gamma'][1], g84=ps['gamma'][2], rm2=ps['rm2'][1], rs=ps['rs'][1], b0=float(np.median(flat[:, h.names.index('b0')]))))
    print(tag, {k: round(v, 2) for k, v in rows[-1].items()}, flush=True); pd.DataFrame(rows).to_csv(A.OUTD / f'rmock_{tag}.csv', index=False)
