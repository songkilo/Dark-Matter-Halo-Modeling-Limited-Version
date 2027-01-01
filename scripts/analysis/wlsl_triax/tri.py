"""Triaxial-halo + SL-selection mocks for the WL+SL model discrimination (reuses scripts/analysis/wlsl read-only).
Truth halo: rho(m), m^2 = x^T M x, volume-preserving axes (a1 a2 a3 = 1) -> same M200/c as spherical. Exact projection:
Sigma_tri(x,y) = Sigma_sph(sqrt(q2(x,y))) / sqrt(M_zz), q2 = [x y](M2 - m m^T/Mzz)[x y]^T. Azimuthal mean -> <g_t> exact via mean-Sigma identity;
theta_E = mean-kappa=1 radius of the azimuthal mean (elliptical-equivalent, same closure as spherical pipeline).
Selection: candidates (WL-only posterior x WL-only population prior x random orientation/shape) importance-weighted by N(theta_E_real; theta_E_true, sqrt(err^2+(0.1 th)^2)).
Fit: spherical lib machinery, 'sys' SL likelihood, 5 models, PSIS-LOO.  python tri.py <truth> <rep0> <rep1> [nsteps]
truth = {tri,sph}_{nfw,g05,beta,burkert}[_lo|_hi]  (lo/hi = median minor/major axis ratio 0.45/0.70, default 0.55)"""
import os, sys, warnings, time; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parents[1] / 'wlsl')); warnings.filterwarnings('ignore')
import lib, numpy as np, pandas as pd, mf, emcee
from lib import T, P
from scipy.spatial.transform import Rotation
from scipy.special import logsumexp
OUT = lib.ROOT / 'outputs' / 'analysis' / 'wlsl_triax'; OUT.mkdir(parents=True, exist_ok=True)
names = lib.sl_clusters(); N = len(names)
KPOOL = 4000; NPH = 24; PH = (np.arange(NPH) + 0.5) * np.pi / NPH; UV = np.stack([np.cos(PH), np.sin(PH)])   # [2,NPH]
HYP = np.load(lib.OUT / 'real_hyper.npz')


def axis_ratios(rng, n, smed):
    s = np.clip(np.exp(np.log(smed) + 0.12 * rng.standard_normal(n)), 0.25, 0.97); q = np.empty(n)
    for i in range(n):
        r = s[i]
        while True:
            u = rng.uniform(-1, 1)
            if rng.uniform() < 1 - u * u: q[i] = (u * (1 - r) + 1 + r) / 2; break
    return q, s


def tri_factor(Rm, q, s):
    """-> (g2[NPH] with q2 = g2 R^2 for unit vectors at angle PH, Mzz)."""
    a = np.array([1, q, s]) * (q * s) ** (-1 / 3); Mm = Rm.T @ np.diag(1 / a ** 2) @ Rm
    Mz = Mm[2, 2]; M2 = Mm[:2, :2] - np.outer(Mm[:2, 2], Mm[:2, 2]) / Mz
    return np.einsum('in,ij,jn->n', UV, M2, UV), Mz


def sig_tri(S, g2, Mz):
    lS = np.log(np.maximum(S, 1e-30)); lR = np.log(T.RG)
    Rq = T.RG[:, None] * np.sqrt(g2)[None]                        # [nRG,NPH]
    St = np.exp(np.interp(np.log(Rq), lR, lS))                    # clipped at ends
    return St.mean(1) / np.sqrt(Mz)


class Clus:
    def __init__(self, i, truth):
        n = names[i]; self.cl = cl = mf.load_cluster(n); self.name = n; self.model = {'nfw': 'nfw', 'g05': 'gnfw', 'beta': 'beta', 'burkert': 'burkert'}[truth.split('_')[1]]
        self.D = lib.load(n, self.model); mod = self.mod = P.MODELS[self.model]
        self.d2, self.S2 = T._twohalo_unit(round(cl.z, 3)); self.lR, self.lRG = np.log(cl.R), np.log(T.RG)
        self.bias = {M: T._bias(10 ** M, cl.z) for M in mf.GM}
        self.base = cl.ds_gas + cl.ds_star; self.gas_b, self.star_b = lib._sbar(cl, cl.ds_gas), lib._sbar(cl, cl.ds_star); self.sci = lib.sigcrit_inv(cl.z, cl.thE[2])[0]
        self.scs0 = cl.sc; L = lib.wl_loglike(self.D, self.D['g']); self.L = L
        h = HYP[f'WL|{self.model if self.model != "gnfw" else "gnfw"}|0']; self.hyp = np.median(h, 0)

    def pred(self, M, y, s, g2, Mz, bias_M):
        cl, mod = self.cl, self.mod; yk = mf.YKIND[self.model]
        r200 = (3 * 10 ** M / (4 * np.pi * 200 * P.rho_crit(cl.z))) ** (1 / 3)
        c = 10 ** y if yk == 'c' else r200 / (10 ** y * mod.k(s))
        p = P.from_M200_c(mod, M, c, s, cl.z); S = mod.sigma(T.RG, p)
        if not np.all(np.isfinite(S)): return None
        S = sig_tri(S, g2, Mz); Sm = T._miscentre(S, mf.FMIS, mf.SIGOFF); ds = T._mean_in(T.RG, Sm) - Sm
        ds = ds + bias_M * self.d2; Sm = Sm + bias_M * self.S2
        di = np.interp(self.lR, self.lRG, ds) + self.base; Si = np.interp(self.lR, self.lRG, Sm) + cl.Sb
        pr = cl.sc * di / np.maximum(1 - cl.fb * cl.sc * Si, 0.05)
        th = lib.theta_variants(cl, lib.sl_sig(S) + bias_M * self.S2, self.gas_b, self.star_b, self.sci)
        return pr, th

    def pool(self, truth, rng, K=KPOOL):
        tri = truth.startswith('tri'); smed = {'lo': 0.45, 'hi': 0.70}.get(truth.split('_')[-1], 0.55) if truth.count('_') > 1 else 0.55
        d = dict(zip(['muM', 'sM', 'a', 'sig', 's0', 'ss'], self.hyp))
        GM, gy = mf.GM, mf.GY[mf.YKIND[self.model]]; gs = mf.GS.get(self.model)
        L = self.L if gs is not None else self.L
        # cell prob: WL-only likelihood x population prior (hyper medians of WL-only fit)
        lp = L.copy(); lp = lp - lp[np.isfinite(lp)].max()
        lp = lp + (-0.5 * ((GM[:, None, None] - d['muM']) / d['sM']) ** 2 - 0.5 * ((gy[None, :, None] - d['a']) / d['sig']) ** 2)
        if gs is not None and truth.split('_')[1] != 'g05': lp = lp + (-0.5 * ((gs[None, None, :] - d['s0']) / d['ss']) ** 2)
        if truth.split('_')[1] == 'g05': 
            m = np.full(lp.shape[2], -np.inf); m[np.argmin(abs(gs - 0.45))] = 0; lp = lp + m[None, None]
        lp[~np.isfinite(L)] = -np.inf; pr_ = np.exp(lp - lp.max()).ravel(); pr_ /= pr_.sum()
        idx = rng.choice(pr_.size, K, p=pr_); iM, iy, is_ = np.unravel_index(idx, lp.shape)
        if tri: q, s3 = axis_ratios(rng, K, smed); Rs = Rotation.random(K, random_state=int(rng.integers(1 << 31))).as_matrix()
        PR, TH, ok = [], [], []
        for k in range(K):
            M = GM[iM[k]] + 0.05 * rng.uniform(-1, 1); y = gy[iy[k]] + 0.5 * (gy[1] - gy[0]) * rng.uniform(-1, 1)
            sh = None if gs is None else (0.5 if truth.split('_')[1] == 'g05' else float(gs[is_[k]] + 0.5 * (gs[1] - gs[0]) * rng.uniform(-1, 1)))
            g2, Mz = tri_factor(Rs[k], q[k], s3[k]) if tri else (np.ones(NPH), 1.0)
            r = None
            try: r = self.pred(M, y, sh, g2, Mz, T._bias(10 ** M, self.cl.z))
            except Exception: pass
            if r is None: ok.append(False); PR.append(np.zeros(len(self.cl.R))); TH.append(np.zeros(25)); continue
            ok.append(True); PR.append(r[0]); TH.append(r[1])
        PR, TH = np.array(PR), np.array(TH); v = rng.choice(25, K, p=lib.WV); th = TH[np.arange(K), v]
        th0, e, _ = self.cl.thE; sd = np.sqrt(e ** 2 + (lib.SIG_MOD * th0) ** 2)
        w = np.exp(-0.5 * ((th - th0) / sd) ** 2) * np.array(ok) * (th > 0); w /= max(w.sum(), 1e-300)
        return PR, w, dict(ess=1 / np.sum(w ** 2), q=np.mean(q) if tri else 1, s=np.mean(s3) if tri else 1, th_med=np.median(th[th > 0]), th0=th0, logc=np.average(gy[iy], weights=w) if w.sum() > 0 else np.nan)


def fit(Ls, z, nsteps, seed, nw=24):
    out = {}; ex = {}
    for m, L in Ls.items():
        h = mf.Hier(m, z, L, False); rng = np.random.default_rng(seed)
        pri = rng.uniform(h.lo, h.hi, (600, h.k)); lp = np.array([h.lp(t) for t in pri]); best = pri[np.argsort(lp)[-nw:]]
        p0 = np.clip(best + 0.02 * (h.hi - h.lo) * rng.standard_normal(best.shape), h.lo + 1e-6, h.hi - 1e-6)
        s = mf.sampler(h, nw, seed); s.run_mcmc(p0, nsteps, progress=False)
        flat = s.get_chain(discard=nsteps // 3, flat=True); out[m] = mf.loo_pointwise(h, flat, ndraw=300, seed=seed)[:2]
        if m == 'gnfw': ex['gam'] = np.percentile(mf.shape_mean(h.names, flat, 'gnfw'), [16, 50, 84])
        if m == 'nfw': ex['logc'] = float(np.median(flat[:, h.names.index('a')]))
    return out, ex


if __name__ == '__main__':
    truth, r0, r1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); NS = int(sys.argv[4]) if len(sys.argv) > 4 else 1200
    rng0 = np.random.default_rng(abs(hash(truth)) % 10 ** 6 if False else sum(map(ord, truth)))
    Dm = {m: [lib.load(n, m) for n in names] for m in lib.MODELS}; z = np.array([float(Dm['nfw'][i]['z']) for i in range(N)])
    t0 = time.time(); pools = []; info = []
    for i in range(N):
        C = Clus(i, truth); PRp, w, inf = C.pool(truth, np.random.default_rng(rng0.integers(1 << 31)))
        pools.append((PRp, w, C.D['C'])); info.append(inf)
    pd.DataFrame(info, index=names).to_csv(OUT / f'pool_{truth}.csv'); print(truth, 'pool', f'{time.time()-t0:.0f}s', 'ess med', np.median([x['ess'] for x in info]), flush=True)
    rows = []
    for rep in range(r0, r1):
        rng = np.random.default_rng(777 * rep + sum(map(ord, truth))); g = []
        for i in range(N):
            PRp, w, Cc = pools[i]
            if w.sum() <= 0: w = np.ones(len(w)) / len(w)
            j = rng.choice(len(w), p=w / w.sum()); g.append(PRp[j] * (1 + 0.055 * rng.standard_normal()) + rng.multivariate_normal(np.zeros(PRp.shape[1]), Cc))
        Ls = {m: np.array([lib.wl_loglike(Dm[m][i], g[i]) + lib.sl_loglike(Dm[m][i], *Dm[m][i]['thE'][:2], True) for i in range(N)]) for m in lib.MODELS}
        res, ex = fit(Ls, z, NS, rep); best, tot, d, se, dec = lib.rule(res)
        cusp = max(('nfw', 'gnfw', 'einasto'), key=lambda m: tot[m]); row = dict(truth=truth, rep=rep, best=best, bestcusp=cusp, d_beta_cusp=tot['beta'] - tot[cusp], d_burk_cusp=tot['burkert'] - tot[cusp],
            g16=ex['gam'][0], gam=ex['gam'][1], g84=ex['gam'][2], logc_nfw=ex['logc'], kmax=max(res[m][1].max() for m in res))
        for m in lib.MODELS: row[f'd_{m}'] = d[m]
        rows.append(row); print(truth, rep, best, round(row['gam'], 2), round(row['d_beta_cusp'], 1), f'{time.time()-t0:.0f}s', flush=True)
        pd.DataFrame(rows).to_csv(OUT / f'rep_{truth}_{r0}_{r1}.csv', index=False)
