"""Measured-BCG WL+SL. pre: per (cluster, model, node) theta_E with Hernquist BCG (M* from LS DR10 W1, Re from tractor shape_r) + satellite SHMR NFW-like stars with the inner 50 kpc cylinder excised
(avoid double count), BCG M* marginalised (0.2 dex lognormal, 5 GH nodes) x LOS kappa_ext (5 nodes); IMF variants Chabrier (M/L_W1=0.6) and Salpeter (+0.25 dex).
fit: hierarchical fits + LOO. python bcg2.py pre [rev] | fit"""
import sys, warnings; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent)); warnings.filterwarnings('ignore')
import lib, numpy as np, pandas as pd, mf, json
from lib import T, P, GM, GY, GS, YKIND, FMIS, SIGOFF
from shear_cat import sigcrit_inv
import shear_model as SM
ML_W1, SIG_M, DSAL, R50 = 0.6, 0.20, 0.25, 0.05
PH = None
def phot():
    d = pd.read_csv(lib.OUT / 'bcg_phot.csv').set_index('cluster'); return d
def setup(name, cl):
    d = phot().loc[name]; lm = d.logL_w1 + np.log10(ML_W1)
    Re = float(np.clip(d.Re_kpc if np.isfinite(d.Re_kpc) else 20., 4., 60.)) / 1000.; a = Re / 1.8153
    c = json.load(open(lib.ROOT / 'outputs/dm_isolation' / f'components_{mf.F(name)}_v2.json')); lM = c['logM200_dm_ref']
    ls = SM.shmr(lM)[1]; r200 = SM.r200_of(lM, cl.z); rs = r200 / SM.C_SAT
    rho_s = 10 ** ls / (4 * np.pi * rs ** 3 * SM._m_nfw(SM.m500_of(lM)[1] * SM.C_SAT))
    Ssat = SM.nfw_sigma_lens(T.RG, rho_s, rs); Msat = np.concatenate([[0], np.cumsum(0.5 * (T.RG[1:] * Ssat[1:] + T.RG[:-1] * Ssat[:-1]) * 2 * np.pi * np.diff(T.RG))]) + np.pi * T.RG[0] ** 2 * Ssat[0]
    M50 = np.interp(R50, T.RG, Msat); sat_b = np.maximum(Msat - M50, 0) / (np.pi * T.RG ** 2)         # excised satellite mean Sigma(<R)
    Hn = lambda Mb: T._mean_in(T.RG, SM.hernquist_sigma(T.RG, Mb, a))
    return lm, a, sat_b, Hn
GH, GW = np.polynomial.hermite_e.hermegauss(5); GW = GW / GW.sum()
def theta_nodes(cl, Sdm, gas_b, sat_b, Hn, lm, sci):
    """Sdm: mean DM Sigma(<R) [nRG]. Returns theta_E [2 (IMF), 25 (bcg node x kappa node)] arcsec."""
    out = np.zeros((2, 25)); RG = T.RG; lR = np.log(RG)
    for im, off in enumerate((0.0, DSAL)):
        kb = np.array([Hn(10 ** (lm + off + SIG_M * x)) for x in GH])                       # [5, nRG]
        for ib in range(5):
            for ik in range(5):
                k = (Sdm + gas_b + sat_b + kb[ib]) * sci + lib.SIG_K * GH[ik] - 1
                pos = np.nonzero(k >= 0)[0]
                if len(pos) == 0: continue
                j = pos[-1]; R = RG[j] if j == len(RG) - 1 else np.exp(np.interp(0, [k[j + 1], k[j]], lR[[j + 1, j]])); out[im, ib * 5 + ik] = R / T.d_ang(cl.z) * 206264.806
    return out
def pre(name, model):
    cl = mf.load_cluster(name); mod = P.MODELS[model]; yk = YKIND[model]; gy = GY[yk]; gs = GS.get(model, [None]); d2, S2 = T._twohalo_unit(round(cl.z, 3)); bias = {M: T._bias(10 ** M, cl.z) for M in GM}
    gas_b = lib._sbar(cl, cl.ds_gas); sci = sigcrit_inv(cl.z, cl.thE[2])[0]; lm, a, sat_b, Hn = setup(name, cl)
    TH = np.zeros((len(GM), len(gy), len(gs), 2, 25), np.float32)
    for i, M in enumerate(GM):
        r200 = (3 * 10 ** M / (4 * np.pi * 200 * P.rho_crit(cl.z))) ** (1 / 3)
        for j, y in enumerate(gy):
            for k, s in enumerate(gs):
                c = 10 ** y if yk == 'c' else r200 / (10 ** y * mod.k(s))
                try: p = P.from_M200_c(mod, M, c, s, cl.z); S = mod.sigma(T.RG, p)
                except Exception: continue
                if not np.all(np.isfinite(S)): continue
                Sm = lib.sl_sig(S) + bias[M] * S2; TH[i, j, k] = theta_nodes(cl, T._mean_in(T.RG, Sm), gas_b, sat_b, Hn, lm, sci)
    np.savez_compressed(lib.CACHE / f'{mf.F(name)}__{model}__b{lib.SLC}.npz', TH=TH); return name, model
if __name__ == '__main__' and sys.argv[1] == 'pre':
    jobs = [(n, m) for n in lib.sl_clusters() for m in lib.MODELS]
    if len(sys.argv) > 2: jobs = jobs[::-1]
    for n, m in jobs:
        if not (lib.CACHE / f'{mf.F(n)}__{m}__b{lib.SLC}.npz').exists(): print(pre(n, m), flush=True)
if __name__ == '__main__' and sys.argv[1] == 'fit':
    from scipy.special import logsumexp
    names = lib.sl_clusters(); N = len(names); Dm = {m: [lib.load(n, m) for n in names] for m in lib.MODELS}; z = np.array([float(Dm['nfw'][i]['z']) for i in range(N)])
    Lwl = {m: np.array([lib.wl_loglike(Dm[m][i], Dm[m][i]['g']) for i in range(N)]) for m in lib.MODELS}
    TB = {m: [np.load(lib.CACHE / f'{mf.F(n)}__{m}__b{lib.SLC}.npz')['TH'].astype(float) for n in names] for m in lib.MODELS}
    def sl(m, i, im):
        th, e = Dm[m][i]['thE'][:2]; s = np.sqrt(e ** 2 + (lib.SIG_MOD * th) ** 2); TH = TB[m][i][..., im, :]
        return logsumexp(-0.5 * ((TH - th) / s) ** 2 - np.log(s), b=np.outer(GW, GW).ravel(), axis=-1)
    V = {'BCG measured, Chabrier': 0, 'BCG measured, Salpeter': 1}
    C = {v: {m: Lwl[m] + np.array([sl(m, i, im) for i in range(N)]) for m in lib.MODELS} for v, im in V.items()}
    def job(v, m, sd):
        h = mf.Hier(m, z, C[v][m], False); ch, lp, tau = mf.run_emcee(h, 1300 + sd + 7 * lib.MODELS.index(m), nw=40, nsteps=5000, burn=1500); return v, m, sd, ch, tau
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=1)(delayed(job)(v, m, sd) for v in V for m in lib.MODELS for sd in range(2)); rows = []; pwall = {}
    for v in V:
        pw = {}; hy = {}
        for m in lib.MODELS:
            r = [x for x in res if x[:2] == (v, m)]; h = mf.Hier(m, z, C[v][m], False); chains = [x[3].astype(float) for x in r]; cv = mf.convergence(chains, h.names, [x[4] for x in r])
            flat = np.concatenate([c.reshape(-1, c.shape[-1]) for c in chains]); el, pk, _ = mf.loo_pointwise(h, flat); pw[m] = (el, pk); hy[m] = (h.names, flat, cv)
        best, tot, d, se, dec = lib.rule(pw); g = hy['gnfw']; ks = g[0].index('s0'); b = hy['beta']; ka = b[0].index('a'); rh = max(hy[m][2].rhat.max() for m in hy)
        cusp = max(('nfw', 'gnfw', 'einasto'), key=lambda m: tot[m]); dd = pw['beta'][0] - pw[cusp][0]
        rows.append(dict(variant=v, best=best, best_cuspy=cusp, gamma=f"{np.median(g[1][:, ks]):.2f} [{np.percentile(g[1][:, ks], 16):.2f},{np.percentile(g[1][:, ks], 84):.2f}]", P_gamma_gt1=float((g[1][:, ks] > 1).mean()), rc_Mpc=10 ** np.median(b[1][:, ka]),
                         d_nfw=d['nfw'], d_gnfw=d['gnfw'], d_einasto=d['einasto'], d_beta=d['beta'], d_burkert=d['burkert'], beta_minus_bestcusp=float(dd.sum()), se_beta_cusp=float(np.sqrt(N * dd.var(ddof=1))), rhat_max=rh, kmax=max(pw[m][1].max() for m in pw)))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(lib.OUT / 'bcg_measured_fit.csv', index=False)
