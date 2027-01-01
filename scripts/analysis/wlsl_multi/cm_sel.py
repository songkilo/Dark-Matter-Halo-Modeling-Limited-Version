"""Prior-consistent / selected-triaxial / gamma_true calibration mocks for the multi-radius WL+SL fit with and without the D19 c-M-z prior.
Truth c_-2 ~ D19 (0.16 dex) x WL posterior (replaces the free-c WL population of calib_multi.py). SL data (M_2D vectors AND theta_E for all clusters) regenerated from the truth.
python cm_sel.py pool <kind>                      kind in sph_g10 sph_g08 sph_g12 sph_g14 tri_g10 -> cache/cmsel_pool_<kind>.pkl
python cm_sel.py rep  <kind> <sel> <r0> <r1> [nsteps]   sel in none (theta_E>0 only) | thr (theta_E >= faintest real) | imp (kernel on real theta_E_i) | ge (theta_E >= real theta_E_i, one-sided upper bound) -> cmsel_<kind>_<sel>_<r0>_<r1>.csv
Fits per rep: nfw,gnfw,beta with D19 0.16 prior and with free c (same mock data)."""
import sys, os, time, pickle, pathlib, warnings; HERE = pathlib.Path(__file__).parent
for p in (HERE, HERE.parents[0] / 'wlsl_triax', HERE.parents[0] / 'wlsl'): sys.path.insert(0, str(p))
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lib, mf, tri, emcee
import calib_multi as CMu, multi_fit as MF, cmprior as CM
from tri import axis_ratios, tri_factor, Rotation, names, N, KPOOL
from lib import T, P
OUTD = MF.OUTD; GT = {'g10': 1.0, 'g08': 0.8, 'g12': 1.2, 'g14': 1.4}; SIGC = 0.16; KP = 3000

class ClusS(CMu.Clus3):
    def __init__(self, i, kind):
        sh = GT[kind.split('_')[1]]; super().__init__(i, 'sph_nfw' if sh == 1.0 else 'sph_g14', 0.0)
        if sh != 1.0: self.truth_sh = sh
    def pred3(self, M, y, s, g2, Mz, bias_M, rng):
        if not self.multi:
            r = CMu.GC.Clus2.pred2(self, M, y, s, g2, Mz, bias_M, rng); return None if r is None else (r[0], None, r[1])
        cl, mod = self.cl, self.mod; yk = mf.YKIND[self.model]; r200 = (3 * 10 ** M / (4 * np.pi * 200 * P.rho_crit(cl.z))) ** (1 / 3); c = 10 ** y if yk == 'c' else r200 / (10 ** y * mod.k(s))
        p = P.from_M200_c(mod, M, c, s, cl.z); S = mod.sigma(T.RG, p)
        if not np.all(np.isfinite(S)): return None
        S = tri.sig_tri(S, g2, Mz); Sm = T._miscentre(S, mf.FMIS, mf.SIGOFF); ds = T._mean_in(T.RG, Sm) - Sm; ds = ds + bias_M * self.d2; Sm = Sm + bias_M * self.S2
        di = np.interp(self.lR, self.lRG, ds) + self.base; Si = np.interp(self.lR, self.lRG, Sm) + cl.Sb; pr = cl.sc * di / np.maximum(1 - cl.fb * cl.sc * Si, 0.05)
        kf = (T._mean_in(T.RG, lib.sl_sig(S) + bias_M * self.S2) + self.gas_b + self.sat_b + self.kb) * self.sci + lib.SIG_K * rng.standard_normal(); k = np.interp(np.log(self.Rk), np.log(T.RG), kf)
        pos = np.nonzero(kf - 1 >= 0)[0]
        if len(pos) == 0: th = 0.0
        else:
            j = pos[-1]; R = T.RG[j] if j == len(T.RG) - 1 else np.exp(np.interp(0, [kf[j + 1] - 1, kf[j] - 1], np.log(T.RG[[j + 1, j]]))); th = R / T.d_ang(cl.z) * 206264.806
        return pr, k, th
    def pool3(self, trix, rng, K=KP):
        GM, gy = mf.GM, mf.GY[mf.YKIND[self.model]]; gs = mf.GS.get(self.model); d = dict(zip(['muM', 'sM', 'a', 'sig', 's0', 'ss'], self.hyp)); lc = CM.logc_d19(self.cl.z)
        lp = self.L - self.L[np.isfinite(self.L)].max() - 0.5 * ((GM[:, None, None] - d['muM']) / d['sM']) ** 2 - 0.5 * ((gy[None, :, None] - lc[:, None, None]) / SIGC) ** 2
        if self.truth_sh is not None:
            m = np.full(lp.shape[2], -np.inf); m[np.argmin(abs(gs - self.truth_sh))] = 0; lp = lp + m[None, None]
        lp[~np.isfinite(self.L)] = -np.inf; pr_ = np.exp(lp - lp.max()).ravel(); pr_ /= pr_.sum(); idx = rng.choice(pr_.size, K, p=pr_); iM, iy, _ = np.unravel_index(idx, lp.shape)
        if trix: q, s3 = axis_ratios(rng, K, 0.55); Rs = Rotation.random(K, random_state=int(rng.integers(1 << 31))).as_matrix()
        PR, KV, TH, EL = [], [], [], []; nk = len(self.Rk) if self.multi else 0
        for k in range(K):
            M = GM[iM[k]] + 0.05 * rng.uniform(-1, 1); y = gy[iy[k]] + 0.5 * (gy[1] - gy[0]) * rng.uniform(-1, 1); g2, Mz = tri_factor(Rs[k], q[k], s3[k]) if trix else (np.ones(tri.NPH), 1.0)
            try: r = self.pred3(M, y, self.truth_sh, g2, Mz, T._bias(10 ** M, self.cl.z), rng)
            except Exception: r = None
            if r is None: PR.append(np.zeros(len(self.cl.R))); KV.append(np.full(nk, 1e3)); TH.append(0.0)
            else: PR.append(r[0]); KV.append(r[1] if self.multi else np.zeros(0)); TH.append(r[2])
            EL.append(Mz ** -0.5)
        return dict(PR=np.array(PR, np.float32), KV=np.array(KV, np.float32) if self.multi else None, TH=np.array(TH), EL=np.array(EL), C=self.D['C'], th0=self.cl.thE[0], e0=self.cl.thE[1])

def fit2(Ls, z, ns, seed, sf, nw=24):
    out = {}; gam = None
    for m, L in Ls.items():
        h = CM.mk(m, z, L, sf); rng = np.random.default_rng(seed); pri = rng.uniform(h.lo, h.hi, (600, h.k)); lp = np.array([h.lp(t) for t in pri]); best = pri[np.argsort(lp)[-nw:]]
        p0 = np.clip(best + 0.02 * (h.hi - h.lo) * rng.standard_normal(best.shape), h.lo + 1e-6, h.hi - 1e-6)
        s = mf.sampler(h, nw, seed); s.run_mcmc(p0, ns, progress=False)
        flat = s.get_chain(discard=ns // 3, flat=True); out[m] = mf.loo_pointwise(h, flat, ndraw=300, seed=seed)[:2]
        if m == 'gnfw': gam = np.percentile(mf.shape_mean(h.names, flat, 'gnfw'), [16, 50, 84])
    return out, gam

if __name__ == '__main__':
    mode, kind = sys.argv[1], sys.argv[2]; pf = MF.CAC / f'cmsel_pool_{kind}.pkl'
    if mode == 'pool':
        rng0 = np.random.default_rng(sum(map(ord, kind))); t0 = time.time(); pools = []
        for i in range(N): pools.append(ClusS(i, kind).pool3(kind.startswith('tri'), np.random.default_rng(rng0.integers(1 << 31)))); print(kind, i, f'{time.time()-t0:.0f}s', flush=True)
        pickle.dump(pools, open(pf, 'wb'))
    else:
        sel, r0, r1 = sys.argv[3], int(sys.argv[4]), int(sys.argv[5]); NS = int(sys.argv[6]) if len(sys.argv) > 6 else 1500; pools = pickle.load(open(pf, 'rb')); FM = ['nfw', 'gnfw', 'beta']
        Dt = MF.Data(FM); Dm, z = Dt.Dm, Dt.z; tmin = min(p['th0'] for p in pools); rows = []; t0 = time.time(); ems = [MF.datacov(MF.BYNAME[names[i]]) if i in Dt.multi else None for i in range(N)]
        for rep in range(r0, r1):
            rng = np.random.default_rng(555 * rep + sum(map(ord, kind + sel))); g, jsel, th_obs, dvs = [], {}, {}, {}; el = []
            for i in range(N):
                P_ = pools[i]; th = P_['TH']; ok = th > 0
                if sel == 'thr': ok = ok & (th >= tmin)
                if sel == 'imp': sd = np.sqrt(P_['e0'] ** 2 + (lib.SIG_MOD * P_['th0']) ** 2); w = np.exp(-0.5 * ((th - P_['th0']) / sd) ** 2) * ok
                elif sel == 'ge':
                    w = ((th >= P_['th0']) & ok).astype(float)
                    if w.sum() < 5: w = np.zeros(len(th)); w[np.argsort(th)[-30:]] = 1.0       # real theta_E beyond the candidate range: take the 1% strongest
                else: w = ok.astype(float)
                if w.sum() <= 0: w = (th > 0).astype(float) if (th > 0).any() else np.ones(len(th))
                j = rng.choice(len(w), p=w / w.sum()); jsel[i] = j; el.append(P_['EL'][j]); g.append(P_['PR'][j] * (1 + 0.055 * rng.standard_normal()) + rng.multivariate_normal(np.zeros(P_['PR'].shape[1]), P_['C']))
                if i in Dt.multi: dvs[i] = P_['KV'][j].astype(float) + rng.multivariate_normal(np.zeros(len(ems[i][1])), ems[i][2])
                else: s_ = np.sqrt(P_['e0'] ** 2 + (lib.SIG_MOD * P_['th0']) ** 2); th_obs[i] = th[j] + s_ * rng.standard_normal()
            SL = {}
            for m in FM:
                SL[m] = []
                for i in range(N):
                    if i in Dt.multi: SL[m].append(Dt.sl(m, i, 0, dvec=dvs[i]))
                    else:
                        o = Dm[m][i]['thE']; Dm[m][i]['thE'] = (th_obs[i],) + tuple(o[1:]); SL[m].append(Dt.sl(m, i, 0)); Dm[m][i]['thE'] = o
            Ls = {m: np.array([lib.wl_loglike(Dm[m][i], g[i]) + SL[m][i] for i in range(N)]) for m in FM}
            row = dict(kind=kind, sel=sel, rep=rep, elong=float(np.mean(el)), elong_pool=float(np.mean([p['EL'][p['TH'] > 0].mean() for p in pools])))
            for tag, sf in (('cm', SIGC), ('fr', None)):
                res, gm = fit2(Ls, z, NS, rep, sf); d = res['gnfw'][0] - res['nfw'][0]; db = res['beta'][0] - res['gnfw'][0]
                row.update({f'g16_{tag}': gm[0], f'gam_{tag}': gm[1], f'g84_{tag}': gm[2], f'd_gnfw_nfw_{tag}': float(d.sum()), f'se_gnfw_nfw_{tag}': float(np.sqrt(N * d.var(ddof=1))), f'd_beta_gnfw_{tag}': float(db.sum()), f'kmax_{tag}': max(res[m][1].max() for m in res)})
            rows.append(row); print(kind, sel, rep, round(row['gam_cm'], 2), round(row['gam_fr'], 2), f'{time.time()-t0:.0f}s', flush=True)
            pd.DataFrame(rows).to_csv(OUTD / f'cmsel_{kind}_{sel}_{r0}_{r1}.csv', index=False)
