"""Joint WL+multi-SL+ACCEPT-T(r) triaxial LOS-selected mocks with SIDM truth. python mock_tri_x.py <sigma_over_m> <rep0> <rep1> [nsteps] [K] [rmin_Mpc]
Lensing from the triaxial (selected) truth as mock_tri.py; X-ray T(r) from the same grid node's spherical 3D mass (HSE sees the 3D mass), f~lnN(ln0.85,0.15), noise = ACCEPT covariance. Fit: SIDM (free c) with the joint likelihood."""
import sys, time, pathlib, json; HERE = pathlib.Path(__file__).parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[0] / 'wlsl_triax')); sys.path.insert(0, str(HERE.parents[0] / 'wlsl_hse'))
import numpy as np, pandas as pd, mock_tri as MT, mock_sidm as MS, sidm_fit as SF, sidm_xfit as XF, acc_lib as A, res_fit as R, mf, lib, multi_fit as MF
from tri import axis_ratios, tri_factor, Rotation
sm, r0, r1 = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); ns = int(sys.argv[4]) if len(sys.argv) > 4 else 1800; K = int(sys.argv[5]) if len(sys.argv) > 5 else 200; rmin = float(sys.argv[6]) if len(sys.argv) > 6 else 0.05
Dt = SF.SData('sidm'); hyp = (json.load(open(MF.OUTD / 'cm_cm16.json'))['models']['nfw']['muM'][1], 0.4); pools = MS.cube_pools(Dt, hyp); ls = np.log10(sm) if sm > 0 else None
Cs = [MT.ClusT(i, 'sph_g10') for i in range(Dt.N)]; tag = f'trix_sm{sm:g}_r{rmin:g}'; rows = __import__('resume').rows(SF.OUTD / f'mockX_{tag}_{r0}_{r1}.csv'); t0 = time.time(); ems = [MF.datacov(MF.BYNAME[Dt.names[i]]) if i in Dt.multi else None for i in range(Dt.N)]
dat = A.load(); XD = {}; GX = {}; GN = {}
for i, n in enumerate(Dt.names):
    if n in A.MAP: XD[i] = A.build(A.prof(dat, A.MAP[n], 0.05, 1.0)); GX[i] = np.load(A.CAC / f'{mf.F(n)}__sidm__res.npz')['G'].astype(float); GN[i] = np.load(A.CAC / f'{mf.F(n)}__nfw__res.npz')['G'].astype(float)
for rep in __import__('resume').todo(rows, r0, r1):
    rng = np.random.default_rng(777331 + 97 * rep + int(1000 * sm)); g, dvs, th_obs, sel_cell = [], {}, {}, {}
    for i in range(Dt.N):
        C = Cs[i]; MT.SF.SP.register(Dt.names[i], 'base'); p = pools[i]; idx = rng.choice(p.size, K, p=p.ravel()); iM, ic = np.unravel_index(idx, p.shape)
        q, s3 = axis_ratios(rng, K, 0.55); Rs = Rotation.random(K, random_state=int(rng.integers(1 << 31))).as_matrix(); PRs, KVs, THs = [], [], []
        for k in range(K):
            g2, Mz = tri_factor(Rs[k], q[k], s3[k]); r = C.pred_node(iM[k], ic[k], ls, g2, Mz, rng); PRs.append(r[0]); KVs.append(r[1]); THs.append(r[2])
        th = np.array(THs); ok = th > 0; w = ((th >= C.cl.thE[0]) & ok).astype(float)
        if w.sum() < 3: w = np.zeros(K); w[np.argsort(th)[-5:]] = 1.0
        j = rng.choice(K, p=w / w.sum()); sel_cell[i] = (iM[j], ic[j]); g.append(PRs[j] * (1 + 0.055 * rng.standard_normal()) + rng.multivariate_normal(np.zeros(len(PRs[j])), C.D['C']))
        if i in Dt.multi: dvs[i] = KVs[j].astype(float) + rng.multivariate_normal(np.zeros(len(ems[i][1])), ems[i][2])
        else: s_ = np.sqrt(C.cl.thE[1] ** 2 + (lib.SIG_MOD * C.cl.thE[0]) ** 2); th_obs[i] = th[j] + s_ * rng.standard_normal()
    Ls = MS.like(Dt, g, dvs, th_obs); Q = np.zeros((3, Dt.N) + GX[next(iter(GX))].shape[:3]); c0 = np.zeros(Dt.N); on = np.zeros(Dt.N, bool)
    for i in XD:
        iM_, ic_ = sel_cell[i]; Gt = MS.interp_s(GX[i][iM_, ic_], ls, 0) if sm > 0 else GN[i][iM_, ic_, 0]; f = np.exp(rng.normal(np.log(0.85), 0.15)); d = dict(XD[i]); d['a'] = rng.multivariate_normal(f * Gt, XD[i]['C']); sel = d['r'] >= rmin - 1e-9
        Q[0, i], Q[1, i], Q[2, i], c0[i] = R.quad(d, GX[i], sel); on[i] = True
    h = XF.HSX(Dt.z, Ls['sidm'], dict(Q=Q, c0=c0, on=on), None, 'free'); ch, tau = SF.fit(h, 1900 + rep, nw=32, nsteps=ns, burn=ns // 3); flat = ch.reshape(-1, ch.shape[-1]); r = SF.summ(flat, h.names); r.update(truth=sm, tag=tag, rep=rep, b0=float(np.median(flat[:, h.names.index('b0')]))); rows.append(r)
    print(tag, rep, round(r['ul95'], 3), round(r['med'], 3), f'{time.time()-t0:.0f}s', flush=True); pd.DataFrame(rows).to_csv(SF.OUTD / f'mockX_{tag}_{r0}_{r1}.csv', index=False)
