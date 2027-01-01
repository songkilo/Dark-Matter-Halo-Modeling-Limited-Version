"""Audit follow-up: is a small scale radius allowed? 5 models x {free, native scale radius fixed 200 kpc, 400 kpc}, WL+SL (measured Hernquist BCG, Chabrier),
PSIS-LOO + R-hat; plus r_s/r_-2 posterior of the free gNFW fit.  python audit_fixrs.py fit | rs
Fixed scale = the model's own: NFW r_s(=r_-2), gNFW r_s (r_-2=(2-g) r_s), Einasto r_s(=r_-2), Burkert r_s (r_-2=K r_s), beta r_c (r_-2=k(b) r_c)."""
import sys, warnings, json; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent)); warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lib, bcg2, mf
from lib import P
from scipy.special import logsumexp
OUT = lib.OUT; GM = mf.GM
names = lib.sl_clusters(); N = len(names)
Dm = {m: [lib.load(n, m) for n in names] for m in lib.MODELS}; z = np.array([float(Dm['nfw'][i]['z']) for i in range(N)])
TB = {m: [np.load(lib.CACHE / f'{mf.F(n)}__{m}__b{lib.SLC}.npz')['TH'].astype(float) for n in names] for m in lib.MODELS}
def Lfull(m):
    wl = np.array([lib.wl_loglike(Dm[m][i], Dm[m][i]['g']) for i in range(N)]); sl = []
    for i in range(N):
        th, e = Dm[m][i]['thE'][:2]; s = np.sqrt(e ** 2 + (lib.SIG_MOD * th) ** 2)
        sl.append(logsumexp(-0.5 * ((TB[m][i][..., 0, :] - th) / s) ** 2 - np.log(s), b=np.outer(bcg2.GW, bcg2.GW).ravel(), axis=-1))
    return wl + np.array(sl)
class HFix(mf.Hier):
    def __init__(self, m, z_, L, rs):
        super().__init__(m, z_, L, False); mod = P.MODELS[m]
        r200 = (3 * 10 ** GM[None] / (4 * np.pi * 200 * np.array([P.rho_crit(x) for x in z_])[:, None])) ** (1 / 3)      # [N,nM]
        ns = 1 if self.gs is None else len(self.gs)
        if self.yk == 'c':
            kk = np.broadcast_to(np.asarray(mod.k(self.gs), float), (ns,)) if self.gs is not None else np.ones(1) * float(mod.k(None))
            self.yc = np.log10(r200[:, :, None] / (rs * kk[None, None]))                                                       # y = log10 c_-2
        else: self.yc = np.full((len(z_), len(GM), ns), np.log10(rs))                                                         # y = log10 r_c [Mpc]
        self.sf = 0.05
        for nm, lo, hi in (('a', 0.5, 0.5001), ('sig', self.sf, self.sf + 1e-4)): i = self.names.index(nm); self.lo[i], self.hi[i] = lo, hi
    def per_cluster(self, th):
        d = self._d(th); wM = mf.pop_w(GM, d['muM'], d['sM'])
        wy = np.exp(-0.5 * ((self.gy[None, None, None] - self.yc[..., None]) / self.sf) ** 2); wy = wy / wy.sum(-1, keepdims=True)   # [N,nM,ns,ny]
        if self.gs is not None:
            ws = mf.pop_w(self.gs, d['s0'], d['ss']); E = self.E
        else: ws = np.ones(1); E = self.E
        v = np.einsum('nmys,nmsy,s->nm', E, wy, ws)
        return np.log(np.maximum(v @ wM, 1e-300)) + self.mx
def mk(m, rs, L): return mf.Hier(m, z, L[m], False) if rs is None else HFix(m, z, L[m], rs)
LL = {m: Lfull(m) for m in lib.MODELS}
def job(m, rs, sd):
    h = mk(m, rs, LL); ch, lp, tau = mf.run_emcee(h, 500 + sd + 3 * lib.MODELS.index(m) + (0 if rs is None else int(rs * 10)), nw=40, nsteps=3200, burn=1000); return m, rs, sd, ch.astype(np.float32), tau
if sys.argv[1] == 'fit':
    from joblib import Parallel, delayed
    todo = [(m, rs, sd) for m in lib.MODELS for rs in (None, 0.2, 0.4) for sd in (0, 1)]
    res = Parallel(n_jobs=2)(delayed(job)(*t) for t in todo); rows = []; pw = {}
    for m in lib.MODELS:
        for rs in (None, 0.2, 0.4):
            r = [x for x in res if x[0] == m and x[1] == rs]; h = mk(m, rs, LL); chains = [x[3].astype(float) for x in r]
            cv = mf.convergence(chains, h.names, [x[4] for x in r]); flat = np.concatenate([c.reshape(-1, c.shape[-1]) for c in chains])
            el, pk, _ = mf.loo_pointwise(h, flat); pw[(m, rs)] = el
            free_pars = [n for n in h.names if not (rs is not None and n in ('a', 'sig'))]; rh = cv[cv.param.isin(free_pars)].rhat.max()
            row = dict(model=m, rs_kpc='free' if rs is None else int(rs * 1000), elpd=el.sum(), se_elpd=float(np.sqrt(N * el.var(ddof=1))), kmax=float(pk.max()), rhat=float(rh))
            if m == 'gnfw': g = flat[:, h.names.index('s0')]; row['gamma'] = f'{np.median(g):.2f} [{np.percentile(g, 16):.2f},{np.percentile(g, 84):.2f}]'; row['P_g_gt1'] = float((g > 1).mean())
            rows.append(row); print(row, flush=True)
    df = pd.DataFrame(rows)
    # difference to free fit (same model) and to best cuspy model at the same fixed r_s
    key = lambda r: None if r == 'free' else r / 1000
    df['d_vs_free'] = [float((pw[(r.model, key(r.rs_kpc))] - pw[(r.model, None)]).sum()) for r in df.itertuples()]
    df['se_d'] = [float(np.sqrt(N * (pw[(r.model, key(r.rs_kpc))] - pw[(r.model, None)]).var(ddof=1))) for r in df.itertuples()]
    # beta - best cuspy (nfw,gnfw,einasto) within each rs column
    cmp = []
    for rs in (None, 0.2, 0.4):
        t = {m: pw[(m, rs)].sum() for m in lib.MODELS}; cusp = max(('nfw', 'gnfw', 'einasto'), key=lambda m: t[m])
        for m in ('beta', 'burkert'):
            d = pw[(m, rs)] - pw[(cusp, rs)]; cmp.append(dict(rs_kpc='free' if rs is None else int(rs * 1000), model=m, best_cuspy=cusp, dELPD=d.sum(), se=float(np.sqrt(N * d.var(ddof=1)))))
    df.to_csv(OUT / 'audit_fixrs.csv', index=False); pd.DataFrame(cmp).to_csv(OUT / 'audit_fixrs_cmp.csv', index=False); print(df.to_string()); print(pd.DataFrame(cmp).to_string())
if sys.argv[1] == 'rs':
    from lib import T
    c = np.load(OUT / 'audit_chain_base.npz'); flat, nm = c['flat'].astype(float), list(c['names']); h = mf.Hier('gnfw', z, LL['gnfw'], False)
    z0 = 0.22; r200 = (3 * 10 ** flat[:, nm.index('muM')] / (4 * np.pi * 200 * P.rho_crit(z0))) ** (1 / 3) * 1000
    g = flat[:, nm.index('s0')]; c2 = 10 ** flat[:, nm.index('a')]; rm2 = r200 / c2; rs_ = rm2 / (2 - g)
    q = lambda x: [float(np.percentile(x, p)) for p in (16, 50, 84)]
    out = dict(pop_rs=q(rs_), pop_rm2=q(rm2), pop_P_rs_lt300=float((rs_ < 300).mean()), pop_P_rs_lt200=float((rs_ < 200).mean()), pop_g_given_rs_lt300=q(g[rs_ < 300]) if (rs_ < 300).sum() > 20 else None, corr_g_logrs=float(np.corrcoef(g, np.log(rs_))[0, 1]), n_rs_lt300=int((rs_ < 300).sum()))
    # intrinsic scatter in log r_s from sig (dex in log c) - report median sig
    out['sig_logc'] = q(flat[:, nm.index('sig')]); out['ss_gamma'] = q(flat[:, nm.index('ss')])
    cp = mf.cluster_posteriors(h, flat, ndraw=300)[0]; rows = []; allrs = []; allg = []
    for i, n in enumerate(names):
        lM, y, g_ = cp[i, :, 0], cp[i, :, 1], cp[i, :, 2]; r2 = (3 * 10 ** lM / (4 * np.pi * 200 * P.rho_crit(z[i]))) ** (1 / 3) * 1000 / 10 ** y; rs_i = r2 / (2 - g_)
        rows.append(dict(cluster=n, rs_kpc=f'{np.median(rs_i):.0f} [{np.percentile(rs_i, 16):.0f},{np.percentile(rs_i, 84):.0f}]', rm2_kpc=f'{np.median(r2):.0f} [{np.percentile(r2, 16):.0f},{np.percentile(r2, 84):.0f}]', P_rs_lt300=float((rs_i < 300).mean()), P_rs_lt200=float((rs_i < 200).mean())))
        allrs.append(rs_i); allg.append(g_)
    allrs, allg = np.concatenate(allrs), np.concatenate(allg); out['cl_pooled_P_rs_lt300'] = float((allrs < 300).mean()); out['cl_pooled_gamma_rs_lt300'] = q(allg[allrs < 300]); out['cl_pooled_gamma_rs_ge300'] = q(allg[allrs >= 300])
    # gamma-r_s volume: P(gamma<1 | rs<300)
    out['cl_pooled_P_g_lt1_given_rs_lt300'] = float((allg[allrs < 300] < 1).mean()); out['cl_pooled_P_rs_lt300_given_g_lt1'] = float((allrs[allg < 1] < 300).mean())
    pd.DataFrame(rows).to_csv(OUT / 'audit_rs_percluster.csv', index=False); json.dump(out, open(OUT / 'audit_rs_pop.json', 'w'), indent=1); print(json.dumps(out, indent=1)); print(pd.DataFrame(rows).to_string())
