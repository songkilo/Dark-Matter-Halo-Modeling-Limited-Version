"""gamma calibration of the measured-BCG WL+SL gNFW estimator (bcg2 model) with mocks (reuses tri.py machinery).
Truth SL: Hernquist BCG (LS W1 M*, Chabrier, Re) at lm + boff dex (+ LOS kappa ~ N(0,SIG_K)) + excised satellites + gas; fit: bcg2 grid (M* marginalised 0.2 dex, Chabrier, fit BCG at lm).
truth = {tri,sph}_{nfw,g14,g07}[_lo|_hi]; boff via argv (0 or 0.2). python gamma_calib.py <truth> <boff> <rep0> <rep1> [nsteps]"""
import sys, time, warnings; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent)); warnings.filterwarnings('ignore')
import tri, numpy as np, pandas as pd, lib, mf, bcg2
from tri import Rotation, axis_ratios, tri_factor, sig_tri, names, N, NPH, KPOOL, OUT, Clus
from lib import T, P
from scipy.special import logsumexp
GAM = {'g14': 1.4, 'g07': 0.7}


class Clus2(Clus):
    def __init__(self, i, truth, boff):
        super().__init__(i, truth.replace('g14', 'nfw').replace('g07', 'nfw'))      # base load as nfw (D, hyper); gnfw handled below
        self.truth_sh = GAM.get(truth.split('_')[1]); kind = truth.split('_')[1]
        if self.truth_sh is not None:
            self.model = 'gnfw'; self.mod = P.MODELS['gnfw']; self.D = lib.load(self.name, 'gnfw'); self.L = lib.wl_loglike(self.D, self.D['g']); self.hyp = np.median(tri.HYP['WL|gnfw|0'], 0)
        self.lm, self.a, self.sat_b, self.Hn = bcg2.setup(self.name, self.cl); self.kb = self.Hn(10 ** (self.lm + boff))
        self.lm_fit = self.lm

    def pred2(self, M, y, s, g2, Mz, bias_M, rng):
        cl, mod = self.cl, self.mod; yk = mf.YKIND[self.model]
        r200 = (3 * 10 ** M / (4 * np.pi * 200 * P.rho_crit(cl.z))) ** (1 / 3)
        c = 10 ** y if yk == 'c' else r200 / (10 ** y * mod.k(s))
        p = P.from_M200_c(mod, M, c, s, cl.z); S = mod.sigma(T.RG, p)
        if not np.all(np.isfinite(S)): return None
        S = sig_tri(S, g2, Mz); Sm = T._miscentre(S, mf.FMIS, mf.SIGOFF); ds = T._mean_in(T.RG, Sm) - Sm
        ds = ds + bias_M * self.d2; Sm = Sm + bias_M * self.S2
        di = np.interp(self.lR, self.lRG, ds) + self.base; Si = np.interp(self.lR, self.lRG, Sm) + cl.Sb
        pr = cl.sc * di / np.maximum(1 - cl.fb * cl.sc * Si, 0.05)
        k = (T._mean_in(T.RG, lib.sl_sig(S) + bias_M * self.S2) + self.gas_b + self.sat_b + self.kb) * self.sci + lib.SIG_K * rng.standard_normal() - 1
        pos = np.nonzero(k >= 0)[0]
        if len(pos) == 0: return pr, 0.0
        j = pos[-1]; lR = np.log(T.RG); R = T.RG[j] if j == len(T.RG) - 1 else np.exp(np.interp(0, [k[j + 1], k[j]], lR[[j + 1, j]]))
        return pr, R / T.d_ang(cl.z) * 206264.806

    def pool2(self, truth, rng, K=KPOOL):
        t = truth.split('_'); trix = t[0] == 'tri'; smed = {'lo': 0.45, 'hi': 0.70}.get(t[-1], 0.55) if len(t) > 2 else 0.55
        d = dict(zip(['muM', 'sM', 'a', 'sig', 's0', 'ss'], self.hyp)); GM, gy = mf.GM, mf.GY[mf.YKIND[self.model]]; gs = mf.GS.get(self.model)
        lp = self.L - self.L[np.isfinite(self.L)].max()
        lp = lp + (-0.5 * ((GM[:, None, None] - d['muM']) / d['sM']) ** 2 - 0.5 * ((gy[None, :, None] - d['a']) / d['sig']) ** 2)
        if self.truth_sh is not None:
            m = np.full(lp.shape[2], -np.inf); m[np.argmin(abs(gs - self.truth_sh))] = 0; lp = lp + m[None, None]
        lp[~np.isfinite(self.L)] = -np.inf; pr_ = np.exp(lp - lp.max()).ravel(); pr_ /= pr_.sum()
        idx = rng.choice(pr_.size, K, p=pr_); iM, iy, _ = np.unravel_index(idx, lp.shape)
        if trix: q, s3 = axis_ratios(rng, K, smed); Rs = Rotation.random(K, random_state=int(rng.integers(1 << 31))).as_matrix()
        PR, TH = [], []
        for k in range(K):
            M = GM[iM[k]] + 0.05 * rng.uniform(-1, 1); y = gy[iy[k]] + 0.5 * (gy[1] - gy[0]) * rng.uniform(-1, 1)
            g2, Mz = tri_factor(Rs[k], q[k], s3[k]) if trix else (np.ones(NPH), 1.0)
            try: r = self.pred2(M, y, self.truth_sh, g2, Mz, T._bias(10 ** M, self.cl.z), rng)
            except Exception: r = None
            if r is None: PR.append(np.zeros(len(self.cl.R))); TH.append(0.0)
            else: PR.append(r[0]); TH.append(r[1])
        PR, th = np.array(PR), np.array(TH); th0, e, _ = self.cl.thE; sd = np.sqrt(e ** 2 + (lib.SIG_MOD * th0) ** 2)
        w = np.exp(-0.5 * ((th - th0) / sd) ** 2) * (th > 0); w /= max(w.sum(), 1e-300)
        return PR, w, dict(ess=1 / np.sum(w ** 2), th_med=np.median(th[th > 0]), th0=th0, TH=th)


if __name__ == '__main__':
    truth, boff, r0, r1 = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); NS = int(sys.argv[5]) if len(sys.argv) > 5 else 1500
    tag = f'{truth}_b{boff:g}'; rng0 = np.random.default_rng(sum(map(ord, truth)) + int(10 * boff))
    FM = ['gnfw', 'beta']; Dm = {m: [lib.load(n, m) for n in names] for m in FM}; z = np.array([float(Dm['gnfw'][i]['z']) for i in range(N)])
    TB = {m: [np.load(lib.CACHE / f'{mf.F(n)}__{m}__b{lib.SLC}.npz')['TH'].astype(float) for n in names] for m in FM}
    def sl(m, i):
        th, e = Dm[m][i]['thE'][:2]; s = np.sqrt(e ** 2 + (lib.SIG_MOD * th) ** 2)
        return logsumexp(-0.5 * ((TB[m][i][..., 0, :] - th) / s) ** 2 - np.log(s), b=np.outer(bcg2.GW, bcg2.GW).ravel(), axis=-1)
    SL = {m: [sl(m, i) for i in range(N)] for m in FM}
    t0 = time.time(); pools = []; info = []
    for i in range(N):
        C = Clus2(i, truth, boff); PRp, w, inf = C.pool2(truth, np.random.default_rng(rng0.integers(1 << 31))); pools.append((PRp, w, C.D['C'])); info.append(inf)
    print(tag, 'pool', f'{time.time()-t0:.0f}s ess med', np.median([x['ess'] for x in info]), flush=True)
    rows = []
    for rep in range(r0, r1):
        rng = np.random.default_rng(777 * rep + sum(map(ord, truth)) + int(10 * boff)); g = []
        for i in range(N):
            PRp, w, Cc = pools[i]
            if w.sum() <= 0: w = np.ones(len(w)) / len(w)
            j = rng.choice(len(w), p=w / w.sum()); g.append(PRp[j] * (1 + 0.055 * rng.standard_normal()) + rng.multivariate_normal(np.zeros(PRp.shape[1]), Cc))
        Ls = {m: np.array([lib.wl_loglike(Dm[m][i], g[i]) + SL[m][i] for i in range(N)]) for m in FM}
        res, ex = tri.fit(Ls, z, NS, rep)
        dd = res['beta'][0] - res['gnfw'][0]
        rows.append(dict(truth=truth, boff=boff, rep=rep, g16=ex['gam'][0], gam=ex['gam'][1], g84=ex['gam'][2], d_beta_gnfw=float(dd.sum()), kmax=max(res[m][1].max() for m in res)))
        print(tag, rep, round(ex['gam'][1], 2), round(rows[-1]['d_beta_gnfw'], 1), f'{time.time()-t0:.0f}s', flush=True)
        pd.DataFrame(rows).to_csv(OUT / f'gc_{tag}_{r0}_{r1}.csv', index=False)
