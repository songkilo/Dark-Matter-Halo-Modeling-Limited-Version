"""BCG/stellar-mass sensitivity of WL+SL. Step 1 (pre): TH for stellar scale factors FS (centre of the 0.3 dex stellar scatter) -> cache/<c>__<m>__f.npz.
Step 2 (fit): real 20-cluster hierarchical fits (no-trend, 2 ens x 40 x 5000) for variants: star x0.5/1/2/3 with 10% theta_E model err, and x1 with 15%.
python bcg.py pre | python bcg.py fit"""
import sys, warnings; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent)); warnings.filterwarnings('ignore')
import lib, numpy as np, pandas as pd, mf
from lib import T, P, GM, GY, GS, YKIND, FMIS, SIGOFF
from shear_cat import sigcrit_inv
FS = [0.5, 2.0, 3.0]
def theta_f(cl, Sm, gas_b, star_b, sci, f):
    Sdm = T._mean_in(T.RG, Sm); k = (Sdm[None] + gas_b[None] + (f * 10 ** (lib.SIG_STAR * lib.VS))[:, None] * star_b[None]) * sci + (lib.SIG_K * lib.VK)[:, None] - 1
    pos = k >= 0; any_ = pos.any(1); j = np.where(any_, k.shape[1] - 1 - np.argmax(pos[:, ::-1], 1), 0); out = np.zeros(25); RG = T.RG; lR = np.log(RG)
    for v in np.nonzero(any_)[0]:
        jj = j[v]; R = RG[jj] if jj == len(RG) - 1 else np.exp(np.interp(0, [k[v, jj + 1], k[v, jj]], lR[[jj + 1, jj]])); out[v] = R / T.d_ang(cl.z) * 206264.806
    return out
def pre(name, model):
    cl = mf.load_cluster(name); mod = P.MODELS[model]; yk = YKIND[model]; gy = GY[yk]; gs = GS.get(model, [None])
    d2, S2 = T._twohalo_unit(round(cl.z, 3)); bias = {M: T._bias(10 ** M, cl.z) for M in GM}
    gas_b, star_b = lib._sbar(cl, cl.ds_gas), lib._sbar(cl, cl.ds_star); sci = sigcrit_inv(cl.z, cl.thE[2])[0]
    TH = np.zeros((len(GM), len(gy), len(gs), len(FS), 25), np.float32)
    for i, M in enumerate(GM):
        r200 = (3 * 10 ** M / (4 * np.pi * 200 * P.rho_crit(cl.z))) ** (1 / 3)
        for j, y in enumerate(gy):
            for k, s in enumerate(gs):
                c = 10 ** y if yk == 'c' else r200 / (10 ** y * mod.k(s))
                try: p = P.from_M200_c(mod, M, c, s, cl.z); S = mod.sigma(T.RG, p)
                except Exception: continue
                if not np.all(np.isfinite(S)): continue
                Sm = T._miscentre(S, FMIS, SIGOFF) + bias[M] * S2
                for q, f in enumerate(FS): TH[i, j, k, q] = theta_f(cl, Sm, gas_b, star_b, sci, f)
    np.savez_compressed(lib.CACHE / f'{mf.F(name)}__{model}__f.npz', TH=TH); return name, model
if __name__ == '__main__' and sys.argv[1] == 'pre':
    jobs = [(n, m) for n in lib.sl_clusters() for m in lib.MODELS if not (lib.CACHE / f'{mf.F(n)}__{m}__f.npz').exists()]; print(len(jobs), flush=True)
    for r in (pre(*j) for j in jobs): print(r, flush=True)
if __name__ == '__main__' and sys.argv[1] == 'fit':
    from joblib import Parallel, delayed
    names = lib.sl_clusters(); N = len(names); Dm = {m: [lib.load(n, m) for n in names] for m in lib.MODELS}; z = np.array([float(Dm['nfw'][i]['z']) for i in range(N)])
    Lwl = {m: np.array([lib.wl_loglike(Dm[m][i], Dm[m][i]['g']) for i in range(N)]) for m in lib.MODELS}
    TF = {m: [np.load(lib.CACHE / f'{mf.F(n)}__{m}__f.npz')['TH'].astype(float) for n in names] for m in lib.MODELS}
    def sl(m, i, f, mod):
        th, e = Dm[m][i]['thE'][:2]; s = np.sqrt(e ** 2 + (mod * th) ** 2)
        TH = Dm[m][i]['TH'].astype(float)[..., None, :] if f == 1 else TF[m][i][..., [FS.index(f)], :]
        from scipy.special import logsumexp
        return logsumexp(-0.5 * ((TH[..., 0, :] - th) / s) ** 2 - np.log(s), b=lib.WV, axis=-1)
    V = {'star x0.5': (0.5, 0.10), 'star x1 (ref)': (1.0, 0.10), 'star x2': (2.0, 0.10), 'star x3': (3.0, 0.10), 'star x1, thE err 15%': (1.0, 0.15)}
    C = {v: {m: Lwl[m] + np.array([sl(m, i, f, e) for i in range(N)]) for m in lib.MODELS} for v, (f, e) in V.items()}
    def job(v, m, sd):
        h = mf.Hier(m, z, C[v][m], False); ch, lp, tau = mf.run_emcee(h, 900 + sd + 7 * lib.MODELS.index(m), nw=40, nsteps=5000, burn=1500); return v, m, sd, ch, tau
    res = Parallel(n_jobs=1)(delayed(job)(v, m, sd) for v in V for m in lib.MODELS for sd in range(2)); rows = []
    for v in V:
        pw = {}; hy = {}
        for m in lib.MODELS:
            r = [x for x in res if x[:2] == (v, m)]; h = mf.Hier(m, z, C[v][m], False); chains = [x[3].astype(float) for x in r]; cv = mf.convergence(chains, h.names, [x[4] for x in r])
            flat = np.concatenate([c.reshape(-1, c.shape[-1]) for c in chains]); el, pk, _ = mf.loo_pointwise(h, flat); pw[m] = (el, pk); hy[m] = (h.names, flat, cv)
        best, tot, d, se, dec = lib.rule(pw)
        g = hy['gnfw']; ks = g[0].index('s0'); b = hy['beta']; ka = b[0].index('a'); rh = max(hy[m][2].rhat.max() for m in hy)
        rows.append(dict(variant=v, best=best, gamma=f"{np.median(g[1][:, ks]):.2f} [{np.percentile(g[1][:, ks], 16):.2f},{np.percentile(g[1][:, ks], 84):.2f}]", rc_Mpc=10 ** np.median(b[1][:, ka]),
                         d_nfw=d['nfw'], d_gnfw=d['gnfw'], d_einasto=d['einasto'], d_beta=d['beta'], se_beta=se['beta'], d_burkert=d['burkert'], se_burkert=se['burkert'], dec_beta=dec['beta'], rhat_max=rh))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(lib.OUT / 'bcg_sensitivity.csv', index=False)
