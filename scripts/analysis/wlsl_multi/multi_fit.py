"""Hierarchical WL+SL fit with multi-radius M_2D(<R) SL likelihood for clusters with public lens models (theta_E kept for the rest).
python multi_fit.py base | teams | rcut | salp   -> outputs/analysis/wlsl_multi/fit_<tag>.json"""
import sys, json, pathlib, re, warnings; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'wlsl')); sys.path.insert(0, str(pathlib.Path(__file__).parent)); warnings.filterwarnings('ignore')
import numpy as np, lib, mf, bcg2
from scipy.special import logsumexp
OUTD = lib.ROOT / 'outputs/analysis/wlsl_multi'; CAC = OUTD / ('cache' + mf.MSUF + lib.SLC)
import os
RHO, FLOOR = float(os.environ.get('SL_RHO', 0.8)), float(os.environ.get('SL_FLOOR', 0.10))   # env override for robustness runs
K = json.load(open(OUTD / 'kdata.json')); BYNAME = {v['name']: v for v in K.values()}

# variants (env-driven; defaults leave the baseline untouched)
WL_SCALE = float(os.environ.get('WL_SCALE', 1.0))                       # multiply the WL g_t data AND its covariance by this factor (mass-scale test)
DOWN = [x for x in os.environ.get('SL_THE_ONLY', '').split(',') if x]  # clusters whose multi-radius SL constraint is replaced by a single theta_E
BOOST_RES = os.environ.get('BOOST_RES', '') == '1'                      # sensitivity test: apply the residual (unapplied) radius-dependent boost B_res = max(1, boost/boost_applied) from gt_v2.json
BOOST_LOG = {}
def resid_boost(name, nb):
    import json as _j, numpy as _np
    f = lib.ROOT / 'outputs/shapes' / f'{mf.F(name)}_gt_v2.json'
    if not f.exists(): return None
    j = _j.load(open(f))
    if 'boost' not in j or 'boost_applied' not in j: return None
    b = _np.array(j['boost'], float); ba = _np.array(j['boost_applied'], float); R = _np.array(j['R_bin'], float)
    ok = _np.isfinite(R) & _np.isfinite(_np.array(j['sc_bar'], float)) & _np.isfinite(_np.array(j['g_t'], float)) & _np.isfinite(_np.diag(_np.array(j['cov_total'], float)))
    if len(b) != len(R) or ok.sum() != nb: BOOST_LOG[name] = 'mismatch'; return None
    f_ = mf.resid_boost(j)[ok]; BOOST_LOG[name] = f_.tolist(); return f_
def wl_scaled(D, name=None):
    s = WL_SCALE; D2 = dict(D); g = D['g'] * s; Ci = D['Ci'] / s ** 2; ld = D['logdet'] + 2 * len(D['g']) * np.log(s)
    if BOOST_RES and name is not None:
        B = resid_boost(name, len(D['g']))
        if B is not None: g = g * B; Ci = Ci / np.outer(B, B); ld = ld + 2 * np.log(B).sum()    # g -> B g, C -> B C B
    if s == 1.0 and not (BOOST_RES and name is not None and BOOST_LOG.get(name) not in (None, 'mismatch')): return lib.wl_loglike(D, D['g'])
    D2['Ci'] = Ci; D2['logdet'] = ld
    return lib.wl_loglike(D2, g)
def tlabel(t): return re.split(r'_v\d|_ltm|_nfw|_v', t)[0].split('_')[0].lower() if not t.startswith('zitrin') else 'zitrin'
def datacov(v, team=None, rmin=0.0, drop=()):
    """returns (mask of radii kept, d [n], C [n,n]) for cluster record v. team: use that team alone (if present) with the all-team covariance.
    mean/sd across teams per radius (nan-aware; radius kept if >=2 teams finite); sigma_j^2 = sd_j^2 + (FLOOR mu_j)^2; corr = RHO off-diagonal."""
    ts = {t: np.array(x, float) for t, x in v['teams'].items() if t not in drop}; A = np.array(list(ts.values())); R = np.array(v['R_kpc'])
    nf = np.isfinite(A).sum(0); ok = (nf >= 2) & (R >= rmin); mu = np.nanmean(A, 0); sd = np.nanstd(A, 0, ddof=1)
    d = mu.copy()
    if team is not None:
        m = [t for t in ts if tlabel(t) == team]
        if m:
            tv = np.nanmean([ts[t] for t in m], 0); d = np.where(np.isfinite(tv), tv, mu)
    sg = np.sqrt(sd ** 2 + (FLOOR * mu) ** 2)[ok]; n = ok.sum(); corr = np.full((n, n), RHO) + (1 - RHO) * np.eye(n)
    return ok, d[ok], corr * np.outer(sg, sg)
def mvn_ll(TH, d, C):
    """TH [...,nR] -> -0.5 chi2 (logdet const)"""
    Ci = np.linalg.inv(C); r = TH - d; return -0.5 * np.einsum('...i,ij,...j->...', r, Ci, r)
class Data:
    def __init__(self, MD=None):
        MD = MD or lib.MODELS; self.names = lib.sl_clusters(); self.N = len(self.names); self.Dm = {m: [lib.load(n, m) for n in self.names] for m in MD}
        self.z = np.array([float(self.Dm[MD[0]][i]['z']) for i in range(self.N)])
        self.Lwl = {m: np.array([wl_scaled(self.Dm[m][i], self.names[i]) for i in range(self.N)]) for m in MD}
        self.TB = {m: [np.load(lib.CACHE / f'{mf.F(n)}__{m}__b{lib.SLC}.npz')['TH'] for n in self.names] for m in MD}
        self.TM = {m: {n: np.load(CAC / f'{mf.F(n)}__{m}__m.npz')['TH'] for n in self.names if n in BYNAME and (CAC / f'{mf.F(n)}__{m}__m.npz').exists()} for m in MD}   # float32 as stored; arithmetic below is float64
        self.multi = [i for i, n in enumerate(self.names) if n in self.TM[MD[0]]]
    def sl(self, m, i, im, **kw):
        n = self.names[i]; W = np.outer(bcg2.GW, bcg2.GW).ravel()
        if n in self.TM[m] and not kw.get('thE_only') and n not in DOWN:
            ok, d, C = datacov(BYNAME[n], **{k: v for k, v in kw.items() if k in ('team', 'rmin', 'drop')}); d = kw['dvec'] if kw.get('dvec') is not None else d; TH = self.TM[m][n][..., im, :, :][..., ok].astype(float)
            return logsumexp(mvn_ll(TH, d, C), b=W, axis=-1)
        th, e = self.Dm[m][i]['thE'][:2]; s = np.sqrt(e ** 2 + (lib.SIG_MOD * th) ** 2); TH = self.TB[m][i][..., im, :].astype(float)
        return logsumexp(-0.5 * ((TH - th) / s) ** 2 - np.log(s), b=W, axis=-1)
    def C(self, m, im=0, **kw): return self.Lwl[m] + np.array([self.sl(m, i, im, **kw) for i in range(self.N)])
def job(Dt, m, sd, im, kw, nsteps=5000, burn=1500):
    h = mf.Hier(m, Dt.z, Dt.C(m, im, **kw), False); ch, lp, tau = mf.run_emcee(h, 1300 + sd + 7 * lib.MODELS.index(m), nw=40, nsteps=nsteps, burn=burn); return m, sd, ch, tau
def fit_variant(Dt, tag, models, im=0, nseed=2, **kw):
    from joblib import Parallel, delayed
    res = Parallel(n_jobs=2)(delayed(job)(Dt, m, sd, im, kw) for m in models for sd in range(nseed)); pw = {}; hy = {}
    for m in models:
        r = [x for x in res if x[0] == m]; h = mf.Hier(m, Dt.z, Dt.C(m, im, **kw), False); chains = [x[2].astype(float) for x in r]; cv = mf.convergence(chains, h.names, [x[3] for x in r])
        flat = np.concatenate([c.reshape(-1, c.shape[-1]) for c in chains]); el, pk, _ = mf.loo_pointwise(h, flat); pw[m] = (el, pk); hy[m] = (h.names, flat, cv)
    out = dict(tag=tag, rhat_max=float(max(hy[m][2].rhat.max() for m in hy)), kmax=float(max(pw[m][1].max() for m in pw)))
    g = hy['gnfw']; s = mf.shape_mean(g[0], g[1], 'gnfw'); out.update(gamma=[float(np.percentile(s, q)) for q in (16, 50, 84)], P_gt1=float((s > 1).mean()))
    if len(models) > 1:
        best, tot, d, se, dec = lib.rule(pw); N = Dt.N; cusp = max(('nfw', 'gnfw', 'einasto'), key=lambda m: tot[m]); dd = pw['beta'][0] - pw[cusp][0]
        out.update(best=best, best_cuspy=cusp, dELPD={m: float(d[m]) for m in d}, dELPD_se={m: float(se[m]) for m in se}, tot={m: float(tot[m]) for m in tot},
                   beta_minus_bestcusp=float(dd.sum()), se_beta_cusp=float(np.sqrt(N * dd.var(ddof=1))))
    json.dump(out, open(OUTD / f'fit_{tag}.json', 'w'), indent=1); print(tag, out, flush=True); return out
if __name__ == '__main__':
    Dt = Data(); print('multi clusters', [Dt.names[i] for i in Dt.multi], flush=True); w = sys.argv[1]
    if w == 'base': fit_variant(Dt, 'base', lib.MODELS); 
    if w == 'thE': fit_variant(Dt, 'thE_only_ref', lib.MODELS, thE_only=True)
    if w == 'salp': fit_variant(Dt, 'salp', lib.MODELS, im=1)
    if w == 'rcut': fit_variant(Dt, 'rcut30', ['gnfw'], rmin=30.)
    if w == 'teams':
        labs = {}
        for v in K.values():
            for t in v['teams']: labs.setdefault(tlabel(t), []).append(v['name'])
        print({k: len(v) for k, v in labs.items()}, flush=True)
        for t, l in labs.items():
            if len(l) >= 3: fit_variant(Dt, 'team_' + t, ['gnfw'], team=t)
