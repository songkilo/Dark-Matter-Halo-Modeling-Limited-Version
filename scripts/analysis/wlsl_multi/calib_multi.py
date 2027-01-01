"""gamma calibration with the multi-radius M_2D(<R) SL likelihood (clusters with public lens models) - mocks as gamma_calib.py (theta_E kept for other clusters).
python calib_multi.py <truth> <boff> <rep0> <rep1> [nsteps]   truth in {sph,tri}_{nfw,g14,g07}"""
import sys, os, time, pathlib, warnings; HERE = pathlib.Path(__file__).parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[0] / 'wlsl_triax')); sys.path.insert(0, str(HERE.parents[0] / 'wlsl')); warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lib, mf, bcg2, tri
import gamma_calib as GC
import multi_fit as MF
from tri import axis_ratios, tri_factor, sig_tri, names, N, NPH, KPOOL, Rotation
from lib import T, P
OUTD = MF.OUTD

class Clus3(GC.Clus2):
    def __init__(self, i, truth, boff):
        super().__init__(i, truth.replace('g08', 'g07'), boff)
        if 'g08' in truth: self.truth_sh = 0.8        # gamma=0.8 truth (grid node 0.75 used for the WL pool selection)
        self.multi = self.name in MF.BYNAME
        if self.multi: self.rec = MF.BYNAME[self.name]; ok, self.dd, self.Cm = MF.datacov(self.rec); self.Rk = np.array(self.rec['R_kpc'])[ok] / 1000.; self.Ci = np.linalg.inv(self.Cm)
    def pred2(self, M, y, s, g2, Mz, bias_M, rng):
        if not self.multi: return super().pred2(M, y, s, g2, Mz, bias_M, rng)
        cl, mod = self.cl, self.mod; yk = mf.YKIND[self.model]
        r200 = (3 * 10 ** M / (4 * np.pi * 200 * P.rho_crit(cl.z))) ** (1 / 3); c = 10 ** y if yk == 'c' else r200 / (10 ** y * mod.k(s))
        p = P.from_M200_c(mod, M, c, s, cl.z); S = mod.sigma(T.RG, p)
        if not np.all(np.isfinite(S)): return None
        S = sig_tri(S, g2, Mz); Sm = T._miscentre(S, mf.FMIS, mf.SIGOFF); ds = T._mean_in(T.RG, Sm) - Sm
        ds = ds + bias_M * self.d2; Sm = Sm + bias_M * self.S2
        di = np.interp(self.lR, self.lRG, ds) + self.base; Si = np.interp(self.lR, self.lRG, Sm) + cl.Sb; pr = cl.sc * di / np.maximum(1 - cl.fb * cl.sc * Si, 0.05)
        k = (T._mean_in(T.RG, lib.sl_sig(S) + bias_M * self.S2) + self.gas_b + self.sat_b + self.kb) * self.sci + lib.SIG_K * rng.standard_normal()
        return pr, np.interp(np.log(self.Rk), np.log(T.RG), k)
    FREE = False
    def pool2(self, truth, rng, K=KPOOL):
        if not self.multi:
            PR, w, inf = super().pool2(truth, rng, K)
            if Clus3.FREE: w = (inf['TH'] > 0).astype(float); w /= max(w.sum(), 1e-300); inf['ess'] = 1 / max(np.sum(w ** 2), 1e-300)   # theta_E regenerated per rep, not matched to the data
            return PR, w, inf
        t = truth.split('_'); trix = t[0] == 'tri'; smed = 0.55
        d = dict(zip(['muM', 'sM', 'a', 'sig', 's0', 'ss'], self.hyp)); GM, gy = mf.GM, mf.GY[mf.YKIND[self.model]]; gs = mf.GS.get(self.model)
        lp = self.L - self.L[np.isfinite(self.L)].max(); lp = lp + (-0.5 * ((GM[:, None, None] - d['muM']) / d['sM']) ** 2 - 0.5 * ((gy[None, :, None] - d['a']) / d['sig']) ** 2)
        if self.truth_sh is not None:
            m = np.full(lp.shape[2], -np.inf); m[np.argmin(abs(gs - self.truth_sh))] = 0; lp = lp + m[None, None]
        lp[~np.isfinite(self.L)] = -np.inf; pr_ = np.exp(lp - lp.max()).ravel(); pr_ /= pr_.sum(); idx = rng.choice(pr_.size, K, p=pr_); iM, iy, _ = np.unravel_index(idx, lp.shape)
        if trix: q, s3 = axis_ratios(rng, K, smed); Rs = Rotation.random(K, random_state=int(rng.integers(1 << 31))).as_matrix()
        PR, KV = [], []
        for k in range(K):
            M = GM[iM[k]] + 0.05 * rng.uniform(-1, 1); y = gy[iy[k]] + 0.5 * (gy[1] - gy[0]) * rng.uniform(-1, 1)
            g2, Mz = tri_factor(Rs[k], q[k], s3[k]) if trix else (np.ones(NPH), 1.0)
            try: r = self.pred2(M, y, self.truth_sh, g2, Mz, T._bias(10 ** M, self.cl.z), rng)
            except Exception: r = None
            if r is None: PR.append(np.zeros(len(self.cl.R))); KV.append(np.full(len(self.Rk), 1e3))
            else: PR.append(r[0]); KV.append(r[1])
        PR, KV = np.array(PR), np.array(KV); r = KV - self.dd; chi = np.einsum('ki,ij,kj->k', r, self.Ci, r); w = np.exp(-0.5 * (chi - chi.min())); w /= w.sum()
        if Clus3.FREE: w = np.where(KV[:, 0] < 900, 1.0, 0.0); w /= w.sum()      # SL-unconstrained pool (WL+prior only); SL data regenerated per rep
        return PR, w, dict(ess=1 / np.sum(w ** 2), chi_min=chi.min(), chi_med=np.median(chi), KV=KV)

if __name__ == '__main__':
    truth, boff, r0, r1 = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); NS = int(sys.argv[5]) if len(sys.argv) > 5 else 1500
    FREE = len(sys.argv) > 6 and sys.argv[6] == 'free'; Clus3.FREE = FREE; tag = f'{truth}_b{boff:g}' + ('_free' if FREE else '') + os.environ.get('SL_TAG', ''); rng0 = np.random.default_rng(sum(map(ord, truth)) + int(10 * boff)); FM = ['gnfw', 'beta']
    Dt = MF.Data(FM); Dm, z = Dt.Dm, Dt.z; SL = {m: [Dt.sl(m, i, 0) for i in range(N)] for m in FM}
    t0 = time.time(); pools = []; info = []; KVs = []; THs = []; CMs = []
    for i in range(N):
        C = Clus3(i, truth, boff); PRp, w, inf = C.pool2(truth, np.random.default_rng(rng0.integers(1 << 31))); pools.append((PRp, w, C.D['C'])); info.append(inf); KVs.append(inf.pop('KV', None)); THs.append(inf.pop('TH', None)); CMs.append(getattr(C, 'Cm', None))
    print(tag, 'pool', f'{time.time()-t0:.0f}s ess med', np.median([x['ess'] for x in info]), 'ess multi', [round(info[i]['ess'], 1) for i in Dt.multi], flush=True)
    rows = []
    for rep in range(r0, r1):
        rng = np.random.default_rng(777 * rep + sum(map(ord, truth)) + int(10 * boff)); g = []; jsel = {}
        for i in range(N):
            PRp, w, Cc = pools[i]
            if w.sum() <= 0: w = np.ones(len(w)) / len(w)
            j = rng.choice(len(w), p=w / w.sum()); jsel[i] = j; g.append(PRp[j] * (1 + 0.055 * rng.standard_normal()) + rng.multivariate_normal(np.zeros(PRp.shape[1]), Cc))
        SLr = SL
        if FREE:
            SLr = {m: list(SL[m]) for m in FM}
            for i in Dt.multi:
                PRp, w, Cc = pools[i]; ok, dd0, Cm = MF.datacov(MF.BYNAME[names[i]]); dv = KVs[i][jsel[i]] + rng.multivariate_normal(np.zeros(len(dd0)), Cm)
                for m in FM: SLr[m][i] = Dt.sl(m, i, 0, dvec=dv)
            for i in range(N):                                              # single-theta_E clusters: regenerate theta_E from the same truth halo
                if i in Dt.multi: continue
                eps = rng.standard_normal()
                for m in FM:
                    o = Dm[m][i]['thE']; o2 = np.array(o, float); o2[0] = max(THs[i][jsel[i]] + np.sqrt(o[1] ** 2 + (lib.SIG_MOD * o[0]) ** 2) * eps, 0.5)
                    Dm[m][i]['thE'] = o2; SLr[m][i] = Dt.sl(m, i, 0); Dm[m][i]['thE'] = o
        Ls = {m: np.array([lib.wl_loglike(Dm[m][i], g[i]) + SLr[m][i] for i in range(N)]) for m in FM}
        res, ex = tri.fit(Ls, z, NS, rep); dd = res['beta'][0] - res['gnfw'][0]
        rows.append(dict(truth=truth, boff=boff, rep=rep, g16=ex['gam'][0], gam=ex['gam'][1], g84=ex['gam'][2], d_beta_gnfw=float(dd.sum()), kmax=max(res[m][1].max() for m in res)))
        print(tag, rep, round(ex['gam'][1], 2), round(rows[-1]['d_beta_gnfw'], 1), f'{time.time()-t0:.0f}s', flush=True)
        pd.DataFrame(rows).to_csv(OUTD / f'gcm_{tag}_{r0}_{r1}.csv', index=False)
