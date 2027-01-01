"""Triaxial (random orientation, LOS-selected: theta_E >= real) mocks with SIDM truth on the grid nodes. python mock_tri.py <sigma_over_m> <rep0> <rep1> [nsteps] [K]
Truth halo = NFW(M,c) + isothermal-core Delta Sigma (table), passed through tri.sig_tri (orientation/elongation) and the cm_sel forward pipeline; fits as mock_sidm (spherical SIDM + NFW)."""
import sys, time, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / 'wlsl_triax')); import sidm_fit as SF, mock_sidm as MS
import numpy as np, pandas as pd, lib, mf, tri, json
import cm_sel as CS, multi_fit as MF
from tri import axis_ratios, tri_factor, Rotation
from lib import T, P
class ClusT(CS.ClusS):
    def pred_node(self, iM, ic, ls, g2, Mz, rng):
        cl = self.cl; M = mf.GM[iM]; y = mf.GY['c'][ic]; p = P.from_M200_c(P.NFW, M, 10 ** y, None, cl.z); S = P.NFW.sigma(T.RG, p[:2])
        if ls is not None: S = S + SF.SP.SIDM.delta(iM, ic, ls)
        S = tri.sig_tri(S, g2, Mz); bias_M = T._bias(10 ** M, cl.z); Sm = T._miscentre(S, mf.FMIS, mf.SIGOFF); ds = T._mean_in(T.RG, Sm) - Sm; ds = ds + bias_M * self.d2; Sm = Sm + bias_M * self.S2
        di = np.interp(self.lR, self.lRG, ds) + self.base; Si = np.interp(self.lR, self.lRG, Sm) + cl.Sb; pr = cl.sc * di / np.maximum(1 - cl.fb * cl.sc * Si, 0.05)
        kf = (T._mean_in(T.RG, lib.sl_sig(S) + bias_M * self.S2) + self.gas_b + self.sat_b + self.kb) * self.sci + lib.SIG_K * rng.standard_normal(); k = np.interp(np.log(self.Rk), np.log(T.RG), kf) if self.multi else None
        pos = np.nonzero(kf - 1 >= 0)[0]
        if len(pos) == 0: th = 0.0
        else:
            j = pos[-1]; R = T.RG[j] if j == len(T.RG) - 1 else np.exp(np.interp(0, [kf[j + 1] - 1, kf[j] - 1], np.log(T.RG[[j + 1, j]]))); th = R / T.d_ang(cl.z) * 206264.806
        return pr, k, th
if __name__ == '__main__':
    sm, r0, r1 = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); ns = int(sys.argv[4]) if len(sys.argv) > 4 else 1800; K = int(sys.argv[5]) if len(sys.argv) > 5 else 200
    Dt = SF.SData('sidm'); hyp = (json.load(open(MF.OUTD / 'cm_cm16.json'))['models']['nfw']['muM'][1], 0.4); pools = MS.cube_pools(Dt, hyp); ls = np.log10(sm) if sm > 0 else None
    Cs = [ClusT(i, 'sph_g10') for i in range(Dt.N)]; tag = f'tri_sm{sm:g}'; rows = []; t0 = time.time(); ems = [MF.datacov(MF.BYNAME[Dt.names[i]]) if i in Dt.multi else None for i in range(Dt.N)]
    for i in range(Dt.N): SF.SP.register(Dt.names[i]) if False else None
    for rep in range(r0, r1):
        rng = np.random.default_rng(31337 + 97 * rep + int(1000 * sm)); g, dvs, th_obs = [], {}, {}
        for i in range(Dt.N):
            C = Cs[i]; SF.SP.register(Dt.names[i], 'base'); p = pools[i]; idx = rng.choice(p.size, K, p=p.ravel()); iM, ic = np.unravel_index(idx, p.shape)
            q, s3 = axis_ratios(rng, K, 0.55); Rs = Rotation.random(K, random_state=int(rng.integers(1 << 31))).as_matrix(); PRs, KVs, THs = [], [], []
            for k in range(K):
                g2, Mz = tri_factor(Rs[k], q[k], s3[k]); r = C.pred_node(iM[k], ic[k], ls, g2, Mz, rng); PRs.append(r[0]); KVs.append(r[1]); THs.append(r[2])
            th = np.array(THs); ok = th > 0; w = ((th >= C.cl.thE[0]) & ok).astype(float)
            if w.sum() < 3: w = np.zeros(K); w[np.argsort(th)[-5:]] = 1.0
            j = rng.choice(K, p=w / w.sum()); g.append(PRs[j] * (1 + 0.055 * rng.standard_normal()) + rng.multivariate_normal(np.zeros(len(PRs[j])), C.D['C']))
            if i in Dt.multi: dvs[i] = KVs[j].astype(float) + rng.multivariate_normal(np.zeros(len(ems[i][1])), ems[i][2])
            else: s_ = np.sqrt(C.cl.thE[1] ** 2 + (lib.SIG_MOD * C.cl.thE[0]) ** 2); th_obs[i] = th[j] + s_ * rng.standard_normal()
        Ls = MS.like(Dt, g, dvs, th_obs)
        for r in MS.fit_both(Dt, Ls, rep, ns): r.update(truth=sm, tag=tag, rep=rep); rows.append(r)
        print(tag, rep, [(r['prior'], round(r['ul95'], 3), round(r['dELPD'], 1)) for r in rows[-2:]], f'{time.time()-t0:.0f}s', flush=True)
        pd.DataFrame(rows).to_csv(SF.OUTD / f'mock_{tag}_{r0}_{r1}.csv', index=False)
