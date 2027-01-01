"""Tier A with a global WL amplitude nuisance A_WL (model Delta-Sigma / shear x A_WL; x = log10 A_WL).
Per-cluster WL likelihood cubes on an amplitude grid (same physics and nuisances as mf.cube; A = 1 slice reproduces cubes_main) and the hierarchical fit with x
sampled jointly with the population hyper-parameters (Gaussian prior N(mu, sd) in x, truncated to the grid).
python scripts/mainfit/awl.py cubes                 (NJ env; -> outputs/mainfit/cubes_awl.npz, not committed)
python scripts/mainfit/ksb_only_cubes.py   (-> cubes_awlk.npz: A_WL acts on the 40 KSB+ clusters only; env AWL_CUBES=cubes_awlk for fit)
python scripts/mainfit/awl.py fit <tag> <mu> <sd>   (NJ env; -> outputs/mainfit/drop_<tag>/{loo.csv, loo_weights.csv, hyper.csv, awl_post.csv}; tag e.g. awl_a / awl_b)"""
import os, sys, time, warnings; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import numpy as np, pandas as pd, mf, config
from scipy.special import logsumexp
warnings.filterwarnings('ignore')
XG = np.round(np.arange(-0.60, 0.4001, 0.05), 3)          # log10 A_WL grid
DROPS = list(config.DROP_CLUSTERS)


def cube_awl(cl, model, sigm=mf.SIGM):
    mod = mf.P.MODELS[model]; yk = mf.YKIND[model]; gy = mf.GY[yk]; gs = mf.GS.get(model, [None]); T = mf.T; P = mf.P
    d2, S2 = T._twohalo_unit(round(cl.z, 3)); lR = np.log(cl.R); lRG = np.log(T.RG); bias = {M: T._bias(10 ** M, cl.z) for M in mf.GM}
    L = np.full((len(XG), len(mf.GM), len(gy), len(gs)), -np.inf)
    base = cl.ds_gas + cl.ds_star; Ci = cl.Cinv; n = len(cl.R); const = -0.5 * (cl.logdet + n * np.log(2 * np.pi))
    scs = np.array([cl.sc * (1 + cl.dlnsc * mf.SIGDZ * x) for x in mf.GHX]); Af = 10.0 ** XG
    for i, M in enumerate(mf.GM):
        r200 = (3 * 10 ** M / (4 * np.pi * 200 * P.rho_crit(cl.z))) ** (1 / 3)
        for j, y in enumerate(gy):
            for k, s in enumerate(gs):
                c = 10 ** y if yk == 'c' else r200 / (10 ** y * mod.k(s))
                try: p = P.from_M200_c(mod, M, c, s, cl.z); S = mod.sigma(T.RG, p)
                except Exception: continue
                if not np.all(np.isfinite(S)): continue
                Sm = T._miscentre(S, mf.FMIS, mf.SIGOFF); ds = T._mean_in(T.RG, Sm) - Sm; ds = ds + bias[M] * d2; Sm = Sm + bias[M] * S2
                di = np.interp(lR, lRG, ds) + base; Si = np.interp(lR, lRG, Sm) + cl.Sb
                den = np.maximum(1 - cl.fb * scs * Si[None], 0.05); pr0 = scs * di[None] / den                      # [5, nb] (A = 1, m = 0)
                for a, A in enumerate(Af):
                    pr = A * pr0; r0 = cl.g[None] - pr; Cr = r0 @ Ci; Cp = pr @ Ci
                    d0 = np.einsum('kb,kb->k', Cr, r0); bb = np.einsum('kb,kb->k', Cp, r0); AA = np.einsum('kb,kb->k', Cp, pr) + 1 / sigm ** 2
                    lk = -0.5 * d0 + bb ** 2 / (2 * AA) - np.log(sigm * np.sqrt(AA)) + const
                    L[a, i, j, k] = logsumexp(lk, b=mf.GHW)
    return np.nan_to_num(L, nan=-np.inf, neginf=-np.inf)


def _job(name):
    cl = mf.load_cluster(name); return name, cl.z, {m: cube_awl(cl, m) for m in mf.MODELS}


def build():
    from joblib import Parallel, delayed
    t = pd.read_csv(mf.OUT / 'sample.csv'); names = [n for n in t.cluster if n not in DROPS]; t0 = time.time()
    res = Parallel(n_jobs=int(os.environ.get('NJ', 6)))(delayed(_job)(n) for n in names)
    z = np.array([r[1] for r in res]); cubes = {m: dict(L=np.array([r[2][m] for r in res])) for m in mf.MODELS}      # L [N, nA, nM, ny, ns]
    np.savez_compressed(mf.OUT / f'cubes_awl{mf.MSUF}.npz', z=z, cubes=np.array(cubes, dtype=object), names=np.array(names), xg=XG); print(f'cubes_awl {time.time() - t0:.0f}s', flush=True)


class HierA(mf.Hier):
    """mf.Hier + global x = log10 A_WL; per-cluster likelihood interpolated linearly (E-space) between the two neighbouring amplitude grid nodes."""
    def __init__(self, model, z, L5, mu, sd, trend=True):
        super().__init__(model, z, L5[:, 0], trend)           # sets sizes / bounds from the first slice
        self.mx = L5.reshape(self.N, -1).max(1); self.E5 = np.ascontiguousarray(np.exp(L5 - self.mx[:, None, None, None, None]).transpose(1, 0, 2, 3, 4)); self.mu, self.sd = mu, sd
        self.names = self.names + ['xA']; self.lo = np.append(self.lo, XG[0]); self.hi = np.append(self.hi, XG[-1]); self.k += 1

    def per_cluster(self, th):
        x = th[-1]; f = (x - XG[0]) / (XG[1] - XG[0]); i = int(min(max(np.floor(f), 0), len(XG) - 2)); w = f - i
        d = self._d(th[:-1]); B, C = d.get('B', 0.0), d.get('C', 0.0)
        wM = mf.pop_w(mf.GM, d['muM'], d['sM'])
        m = d['a'] + B * self.x[:, None] + C * (mf.GM[None] - mf.MPIV)
        wy = mf.pop_w(self.gy[None, None], m[..., None], d['sig'])
        if self.gs is not None:
            ws = mf.pop_w(self.gs, d['s0'], d['ss'])
            E = (1 - w) * (self.E5[i] @ ws) + w * (self.E5[i + 1] @ ws)
        else: E = (1 - w) * self.E5[i][..., 0] + w * self.E5[i + 1][..., 0]
        v = np.einsum('nmy,nmy->nm', E, wy)
        return np.log(np.maximum(v @ wM, 1e-300)) + self.mx

    def lp(self, th):
        l = super().lp(th)
        return l - 0.5 * ((th[-1] - self.mu) / self.sd) ** 2 if np.isfinite(l) else l


def fit_job(args):
    model, seed, sel, mu, sd = args
    d = np.load(mf.OUT / (os.environ.get('AWL_CUBES', 'cubes_awl') + '.npz'), allow_pickle=True); L = d['cubes'].item()[model]['L']; z = np.asarray(d['z'])
    h = HierA(model, z[sel], L[sel], mu, sd); ch, lp, tau = mf.run_emcee(h, seed); return model, seed, ch, tau


def fit(tag, mu, sd):
    from joblib import Parallel, delayed
    OD = mf.OUT / f'drop_{tag}'; OD.mkdir(exist_ok=True)
    d = np.load(mf.OUT / (os.environ.get('AWL_CUBES', 'cubes_awl') + '.npz'), allow_pickle=True); z = np.asarray(d['z']); N = len(z); sel = np.arange(N); cu = d['cubes'].item()
    res = Parallel(n_jobs=int(os.environ.get('NJ', 6)))(delayed(fit_job)((m, 1000 + sd_ + 17 * mf.MODELS.index(m), sel, mu, sd)) for m in mf.MODELS for sd_ in range(2))
    el, rows, hy, ap = {}, [], [], []
    for m in mf.MODELS:
        chains = [r[2].astype(float) for r in res if r[0] == m]; taus = [r[3] for r in res if r[0] == m]
        h = HierA(m, z[sel], cu[m]['L'][sel], mu, sd); cv = mf.convergence(chains, h.names, taus); flat = np.concatenate([c.reshape(-1, c.shape[-1]) for c in chains])
        e, pk, ploo = mf.loo_pointwise(h, flat); el[m] = (e, pk, cv.rhat.max()); hy.append(dict(model=m, **{n: float(np.median(flat[:, k])) for k, n in enumerate(h.names)}))
        ap.append(dict(model=m, x_med=float(np.median(flat[:, -1])), x_sd=float(flat[:, -1].std()), x_lo16=float(np.percentile(flat[:, -1], 16)), x_hi84=float(np.percentile(flat[:, -1], 84)), rhat=float(cv.rhat.max())))
        np.save(OD / f'xA_{m}.npy', flat[::max(1, len(flat) // 4000), -1].astype(np.float32))
    tot = {m: el[m][0].sum() for m in mf.MODELS}; best = max(tot, key=tot.get)
    for m in mf.MODELS:
        dd = el[best][0] - el[m][0]; rows.append(dict(model=m, N=len(dd), elpd=tot[m], dELPD_vs_best=tot[m] - tot[best], se_diff=0.0 if m == best else float(np.sqrt(len(dd) * dd.var(ddof=1))), k_max=float(el[m][1].max()), rhat_max=float(el[m][2]), best=best))
    E = np.column_stack([el[m][0] for m in mf.MODELS]); w = mf.stacking(E); np.savez(OD / 'loo_pointwise.npz', elpd=E, models=np.array(mf.MODELS))
    pd.DataFrame(rows).to_csv(OD / 'loo.csv', index=False); pd.DataFrame(dict(model=mf.MODELS, weight=w, weight_pbma=np.nan)).to_csv(OD / 'loo_weights.csv', index=False)
    pd.DataFrame(hy).to_csv(OD / 'hyper.csv', index=False); pd.DataFrame(ap).to_csv(OD / 'awl_post.csv', index=False)
    print(pd.DataFrame(rows).round(2).to_string()); print('stacking', dict(zip(mf.MODELS, np.round(w, 3)))); print(pd.DataFrame(ap).round(3).to_string())


if __name__ == '__main__':
    if sys.argv[1] == 'cubes': build()
    elif sys.argv[1] == 'fit': fit(sys.argv[2], float(sys.argv[3]), float(sys.argv[4]))
