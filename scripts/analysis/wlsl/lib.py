"""WL+SL model discrimination library. Precompute per (cluster, model) grid predictions (WL g_t at 5 dz nodes, m=0) and
theta_E on a 5x5 systematics grid (stellar/BCG-mass scale lognormal SIG_STAR dex x LOS kappa_ext N(0,SIG_K)), reusing scripts/mainfit/mf.py physics.
Then WL likelihood for ANY data vector (real or mock) is cheap linear algebra. Units Mpc, Msun."""
import sys, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts' / 'mainfit'))
import numpy as np, pandas as pd, mf
from mf import T, P, GM, GY, GS, YKIND, GHX, GHW, SIGM, SIGDZ, FMIS, SIGOFF
from scipy.special import logsumexp
from shear_cat import sigcrit_inv
OUT = ROOT / 'outputs' / 'analysis' / 'wlsl'; CACHE = OUT / ('cache' + mf.MSUF)
SL_MISC = os.environ.get('SL_MISC') == '1'            # 1: variant (WL miscentring kernel also in the SL prediction); default: SL centred on the kappa peak
SLC = '' if SL_MISC else '_slcen'                    # suffix of the SL grids (theta_E: __b{SLC}.npz, multi-radius: cache{SLC})
def sl_sig(S): return T._miscentre(S, FMIS, SIGOFF) if SL_MISC else S
SIG_STAR, SIG_K, SIG_MOD = 0.30, 0.04, 0.10          # BCG/stellar mass dex, LOS kappa_ext, extra theta_E model error (fraction)
V5x, W5 = np.polynomial.hermite_e.hermegauss(5); W5 = W5 / W5.sum()
VS = np.repeat(V5x, 5); VK = np.tile(V5x, 5); WV = np.outer(W5, W5).ravel()      # 25 variants (star node major)
CEN = 12                                                                         # central variant (0,0)
MODELS = mf.MODELS


def sl_clusters():
    t = pd.read_csv(mf.OUT / 'sample.csv'); return t[t.sl].cluster.tolist()


def _sbar(cl, ds):
    """mean Sigma(<R) on RG of one baryon component (ds must be cl.ds_gas or cl.ds_star)"""
    if cl.gas_sbar is not None: assert ds is cl.ds_gas or ds is cl.ds_star; return cl.gas_sbar if ds is cl.ds_gas else cl.star_sbar
    n = min(3, len(ds)); ok = ds[:n] > 0
    if ok.sum() < 2: return np.zeros_like(T.RG)
    sl = np.polyfit(np.log(cl.R[:n][ok]), np.log(ds[:n][ok]), 1)[0]; s_ = float(np.clip(-sl, 0.3, 1.8))
    return 2 * ds[:n][ok][0] * (T.RG / cl.R[:n][ok][0]) ** (-s_) / s_ / 1.0


def theta_variants(cl, Sm, gas_b, star_b, sci):
    """theta_E [arcsec] for the 25 (star-scale, kappa_ext) variants; outermost crossing of mean kappa=1; 0 if none."""
    Sdm = T._mean_in(T.RG, Sm)
    fs = 10 ** (SIG_STAR * VS)[:, None]
    k = (Sdm[None] + gas_b[None] + fs * star_b[None]) * sci + (SIG_K * VK)[:, None] - 1       # [25, nRG]
    pos = k >= 0; any_ = pos.any(1); j = np.where(any_, k.shape[1] - 1 - np.argmax(pos[:, ::-1], 1), 0)
    out = np.zeros(25); RG = T.RG; lR = np.log(RG)
    for v in np.nonzero(any_)[0]:
        jj = j[v]
        R = RG[jj] if jj == len(RG) - 1 else np.exp(np.interp(0, [k[v, jj + 1], k[v, jj]], lR[[jj + 1, jj]]))
        out[v] = R / T.d_ang(cl.z) * 206264.806
    return out


def precompute(name, model):
    cl = mf.load_cluster(name); mod = P.MODELS[model]; yk = YKIND[model]; gy = GY[yk]; gs = GS.get(model, [None])
    d2, S2 = T._twohalo_unit(round(cl.z, 3)); lR = np.log(cl.R); lRG = np.log(T.RG)
    bias = {M: T._bias(10 ** M, cl.z) for M in GM}
    nb = len(cl.R); PR = np.full((len(GM), len(gy), len(gs), 5, nb), np.nan, np.float32); TH = np.zeros((len(GM), len(gy), len(gs), 25), np.float32)
    base = cl.ds_gas + cl.ds_star; gas_b, star_b = _sbar(cl, cl.ds_gas), _sbar(cl, cl.ds_star); sci = sigcrit_inv(cl.z, cl.thE[2])[0]
    scs = np.array([cl.sc * (1 + cl.dlnsc * SIGDZ * x) for x in GHX])
    for i, M in enumerate(GM):
        r200 = (3 * 10 ** M / (4 * np.pi * 200 * P.rho_crit(cl.z))) ** (1 / 3)
        for j, y in enumerate(gy):
            for k, s in enumerate(gs):
                c = 10 ** y if yk == 'c' else r200 / (10 ** y * mod.k(s))
                try: p = P.from_M200_c(mod, M, c, s, cl.z); S = mod.sigma(T.RG, p)
                except Exception: continue
                if not np.all(np.isfinite(S)): continue
                Sm = T._miscentre(S, FMIS, SIGOFF); ds = T._mean_in(T.RG, Sm) - Sm
                ds = ds + bias[M] * d2; Sm = Sm + bias[M] * S2
                di = np.interp(lR, lRG, ds) + base; Si = np.interp(lR, lRG, Sm) + cl.Sb
                den = np.maximum(1 - cl.fb * scs * Si[None], 0.05); PR[i, j, k] = scs * di[None] / den
                TH[i, j, k] = theta_variants(cl, sl_sig(S) + bias[M] * S2, gas_b, star_b, sci)
    np.savez_compressed(CACHE / f'{mf.F(name)}__{model}.npz', PR=PR, TH=TH, g=cl.g, Ci=cl.Cinv, C=cl.C, logdet=cl.logdet, z=cl.z, thE=np.array(cl.thE))
    return name, model


THE_SCALE = float(os.environ.get('THE_SCALE', 1.0))     # sensitivity test: catalogue theta_E (effective radius of the critical area) -> circular radius with mean kappa = 1 (about 0.9 for the lens-map clusters)
def load(name, model):
    d = np.load(CACHE / f'{mf.F(name)}__{model}.npz'); o = {k: d[k] for k in d.files}; th = mf.thE_of(name); o['thE'] = np.array(th) if th is not None else o['thE']; o['thE'] = np.r_[o['thE'][:2] * THE_SCALE, o['thE'][2:]] if THE_SCALE != 1 else o['thE']; return o   # theta_E, err live from theta_E.csv (cached copy may be stale)


def wl_loglike(D, g, sigm=SIGM):
    """[nM,ny,ns] WL log-lik (m analytic, dz GH marginalised) for data vector g. D from load()."""
    PR = np.nan_to_num(D['PR'].astype(float), nan=0.0); bad = ~np.isfinite(D['PR'][..., 0, 0])
    Ci = D['Ci']; n = PR.shape[-1]; const = -0.5 * (D['logdet'] + n * np.log(2 * np.pi))
    r0 = g - PR; Cr = r0 @ Ci; Cp = PR @ Ci
    d0 = np.einsum('...b,...b->...', Cr, r0); bb = np.einsum('...b,...b->...', Cp, r0); A = np.einsum('...b,...b->...', Cp, PR) + 1 / sigm ** 2
    lk = -0.5 * d0 + bb ** 2 / (2 * A) - np.log(sigm * np.sqrt(A)) + const
    L = logsumexp(lk, b=GHW, axis=-1); L[bad] = -np.inf; return L


def sl_loglike(D, th_obs, err, sys):
    """[nM,ny,ns] SL log-lik. sys=False: quoted Gaussian error, central variant (as mainfit 'sl'). sys=True: err^2+(SIG_MOD th_obs)^2, marginal over BCG-mass x LOS variants."""
    TH = D['TH'].astype(float)
    if not sys: return -0.5 * ((TH[..., CEN] - th_obs) / err) ** 2
    s = np.sqrt(err ** 2 + (SIG_MOD * th_obs) ** 2)
    return logsumexp(-0.5 * ((TH - th_obs) / s) ** 2 - np.log(s), b=WV, axis=-1)


def loo_compare(Ls, z, trend=False, nw=24, nsteps=1500, burn=500, ndraw=300, seed=0):
    """Ls: {model: L[N,nM,ny,ns]} -> dict(model -> (elpd_i, pareto_k)). Hierarchical emcee fit + PSIS-LOO per model."""
    out = {}
    for m, L in Ls.items():
        h = mf.Hier(m, z, L, trend); rng = np.random.default_rng(seed)
        import emcee
        pri = rng.uniform(h.lo, h.hi, (600, h.k)); lp = np.array([h.lp(t) for t in pri]); best = pri[np.argsort(lp)[-nw:]]
        p0 = np.clip(best + 0.02 * (h.hi - h.lo) * rng.standard_normal(best.shape), h.lo + 1e-6, h.hi - 1e-6)
        s = mf.sampler(h, nw, seed); s.run_mcmc(p0, nsteps, progress=False)
        flat = s.get_chain(discard=burn, flat=True)
        el, pk, _ = mf.loo_pointwise(h, flat, ndraw=ndraw, seed=seed); out[m] = (el, pk)
    return out


def rule(res, models=MODELS):
    """res: {model:(elpd_i,pk)} -> (best, tot dict, dELPD dict, se dict, decisive dict (best vs m))."""
    tot = {m: res[m][0].sum() for m in models}; best = max(tot, key=tot.get); N = len(res[best][0]); d, se, dec = {}, {}, {}
    for m in models:
        dd = res[best][0] - res[m][0]; d[m] = tot[m] - tot[best]; se[m] = 0.0 if m == best else float(np.sqrt(N * dd.var(ddof=1)))
        dec[m] = bool(m != best and -d[m] > 4 and -d[m] > 2 * se[m])
    return best, tot, d, se, dec
