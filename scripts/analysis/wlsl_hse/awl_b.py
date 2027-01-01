"""Tier B (WL+multi-SL+resolved ACCEPT T) with the global WL amplitude nuisance A_WL (model shear x A_WL against fixed data; x = log10 A_WL ~ N(mu, sd), truncated to the grid, sampled jointly).
Same convention as scripts/mainfit/awl.py. Hook: env AWL_PRIOR='mu,sd' (+ AWL_TAG, e.g. awl_cal / awl_broad); res_fit.py and sidm_xfit.py dispatch here.
  python awl_b.py rfit  -> outputs/analysis/wlsl_hse/rfit_<tag>.json (+ xA posterior)     python awl_b.py sidm -> outputs/analysis/sidm/realX_<tag>.json"""
import os, sys, json, time, pathlib; HERE = pathlib.Path(__file__).parent
for p in (HERE, HERE.parents[0] / 'sidm', HERE.parents[0] / 'wlsl', HERE.parents[0] / 'wlsl_multi'): sys.path.insert(0, str(p))
import numpy as np, acc_lib as A, mf, lib, res_fit as R, hse_fit as F, multi_fit as MF
from scipy.special import logsumexp
XG = np.round(np.arange(-0.60, 0.4001, 0.05), 3)
def prior(): mu, sd = [float(v) for v in os.environ['AWL_PRIOR'].split(',')]; return mu, sd, os.environ.get('AWL_TAG', 'awl')
def wl_x(D):
    """[nx,nM,ny,ns] WL log-lik for model shear x A on the x grid"""
    return np.stack([lib.wl_loglike(dict(D, PR=D['PR'].astype(float) * 10.0 ** x), D['g']) for x in XG])
def L5_of(Dt, m, nm=None):
    nm = nm or m; sl = Dt.C(nm, 0) - Dt.Lwl[nm]
    return np.stack([wl_x(Dt.Dm[nm][i]) for i in range(Dt.N)]).transpose(1, 0, 2, 3, 4) + sl[None]   # [nx,N,nM,ny,ns]
def wts(x):
    f = (x - XG[0]) / (XG[1] - XG[0]); i = int(min(max(np.floor(f), 0), len(XG) - 2)); return i, f - i
class HierRA(R.HierR):
    def __init__(self, m, z, L5, hs, mu, sd, bmean=0.2, bsd=0.1):
        super().__init__(m, z, L5[0], hs, bmean, bsd); self.mu, self.sd = mu, sd; self.mx = L5.transpose(1, 0, 2, 3, 4).reshape(self.N, -1).max(1)
        self.E5 = np.exp(L5 - self.mx[None, :, None, None, None]); self.cells = [np.nonzero((self.E5[:, n].max(0) > 1e-6).ravel())[0] for n in self.idx]
        self.names = self.names + ['xA']; self.lo = np.append(self.lo, XG[0]); self.hi = np.append(self.hi, XG[-1]); self.k += 1
    def per_cluster(self, th):
        i, w = wts(th[-1]); self.E = (1 - w) * self.E5[i] + w * self.E5[i + 1]; return R.HierR.per_cluster(self, th[:-1])
    def lp(self, th):
        if np.any(th < self.lo) or np.any(th > self.hi): return -np.inf
        d = self._d(th); pr = -0.5 * ((d['muM'] - 14.9) / 0.5) ** 2 - 0.5 * (d['sM'] / 0.5) ** 2 - 0.5 * (d['sig'] / 0.3) ** 2 - 0.5 * ((d['b0'] - self.bmean) / self.bsd) ** 2 - 0.5 * (d['sigb'] / 0.2) ** 2 - 0.5 * ((d['xA'] - self.mu) / self.sd) ** 2
        if self.gs is not None: pr += -0.5 * (d['ss'] / (0.5 * (self.gs[-1] - self.gs[0]))) ** 2
        l = self.per_cluster(th).sum(); return float(l + pr) if np.isfinite(l) else -np.inf
def job(m, z, L5, hs, mu, sd, sdd, nsteps, burn):
    h = HierRA(m, z, L5, hs, mu, sd); ch, lp, tau = mf.run_emcee(h, 6100 + sdd + 7 * lib.MODELS.index(m), nw=40, nsteps=nsteps, burn=burn); return m, sdd, ch.astype(np.float32), tau
def run_rfit(nj=3, nsteps=4000, burn=1300):
    from joblib import Parallel, delayed
    mu, sd, tag = prior(); Dt = MF.Data(); inv = A.H.inventory().set_index('cluster'); models = lib.MODELS; N = Dt.N; o = {}
    L5 = {m: L5_of(Dt, m) for m in models}; hs = {m: R.arrays(Dt, inv, m, o) for m in models}
    res = Parallel(n_jobs=nj)(delayed(job)(m, Dt.z, L5[m], hs[m], mu, sd, s, nsteps, burn) for m in models for s in range(2)); pw = {}; hy = {}
    for m in models:
        r = [x for x in res if x[0] == m]; h = HierRA(m, Dt.z, L5[m], hs[m], mu, sd); chains = [x[2].astype(float) for x in r]; cv = mf.convergence(chains, h.names, [x[3] for x in r])
        flat = np.concatenate([c.reshape(-1, c.shape[-1]) for c in chains]); el, pk, _ = mf.loo_pointwise(h, flat); pw[m] = (el, pk); hy[m] = (h.names, flat, cv)
    out = dict(tag=tag, opts=dict(awl_prior=[mu, sd]), n_x=int(hs[models[0]]['on'].sum()), models={}); z0 = float(np.median(Dt.z)); ref = 'gnfw'
    q = lambda x: [float(np.percentile(x, p)) for p in (16, 50, 84)]
    for m in models:
        names, flat, cv = hy[m]; d = pw[m][0] - pw[ref][0]; e = dict(elpd=float(pw[m][0].sum()), d_vs_gnfw=float(d.sum()), se=float(np.sqrt(N * d.var(ddof=1))) if m != ref else 0.0, kmax=float(pw[m][1].max()), rhat=float(cv.rhat.max()))
        e['b0'] = q(flat[:, names.index('b0')]); e['sigb'] = q(flat[:, names.index('sigb')]); e['xA'] = q(flat[:, names.index('xA')]); e.update(F.popstats(m, names, flat[:, :-1], z0)) if False else e.update(F.popstats(m, names, flat, z0)); out['models'][m] = e
    json.dump(out, open(A.OUTD / f'rfit_{tag}.json', 'w'), indent=1); print(tag, {m: (round(e['d_vs_gnfw'], 1), round(e['se'], 1), round(e['kmax'], 2), round(e['rhat'], 3), e.get('gamma'), e['xA']) for m, e in out['models'].items()}, flush=True)
def run_sidm(nsteps=3000):
    import sidm_fit as SF, sidm_xfit as SX
    mu, sd, tag = prior(); Dt = SF.SData('sidm'); inv = A.H.inventory().set_index('cluster'); o = {}; hs = SX.sidm_arrays(Dt, inv, o); L5 = L5_of(Dt, 'sidm', 'sidm')
    class HSXA(SX.HSX):
        def __init__(self):
            super().__init__(Dt.z, L5[0], hs, None, 'free', bmean=0.2); mx = L5.transpose(1, 0, 2, 3, 4).reshape(Dt.N, -1).max(1); self.mx = mx
            self.logE5 = np.maximum(L5 - mx[None, :, None, None, None], -700.0); self.cells = [np.nonzero((self.logE5[:, n].max((0, -1)) > np.log(1e-6)).ravel())[0] for n in self.idx]
            self.names = self.names + ['xA']; self.lo = np.append(self.lo, XG[0]); self.hi = np.append(self.hi, XG[-1]); self.k += 1
        def per_cluster(self, th):
            i, w = wts(th[-1]); t = th[:-1]; ls = t[self.names.index('ls')]
            self.logE = self.logE5[i]; E0 = self.Es(ls); self.logE = self.logE5[i + 1]; E1 = self.Es(ls); self.E_mix = (1 - w) * E0 + w * E1
            sv = self.Es; self.Es = lambda _ls: self.E_mix
            try: return SX.HSX.per_cluster(self, t)
            finally: self.Es = sv
        def lp(self, th):
            if np.any(th < self.lo) or np.any(th > self.hi): return -np.inf
            d = self._d(th); pr = -0.5 * ((d['muM'] - 14.9) / 0.5) ** 2 - 0.5 * (d['sM'] / 0.5) ** 2 - 0.5 * (d['sig'] / 0.3) ** 2 - 0.5 * ((d['b0'] - self.bmean) / self.bsd) ** 2 - 0.5 * (d['sigb'] / 0.2) ** 2 - 0.5 * ((d['xA'] - mu) / sd) ** 2
            l = self.per_cluster(th).sum(); return float(l + pr) if np.isfinite(l) else -np.inf
    h = HSXA(); t0 = time.time(); chains, taus = [], []
    for s in range(2): ch, tau = SF.fit(h, 5100 + s, nw=40, nsteps=nsteps, burn=int(nsteps * 0.35)); chains.append(ch.astype(float)); taus.append(tau)
    cv = mf.convergence(chains, h.names, taus); flat = np.concatenate([c.reshape(-1, c.shape[-1]) for c in chains]); el, pk, _ = mf.loo_pointwise(h, flat, ndraw=600)
    out = dict(variant='X_' + tag, awl_prior=[mu, sd], n=Dt.N, nx=int(hs['on'].sum()), secs=time.time() - t0, rhat_max=float(cv.rhat.max()), kmax=float(pk.max()), elpd=float(el.sum()), xA=[float(np.percentile(flat[:, -1], p)) for p in (16, 50, 84)]); out.update(SF.summ(flat[:, :-1], h.names[:-1]))
    json.dump(out, open(SF.OUTD / f'realX_{tag}.json', 'w'), indent=1); print(out, flush=True)
if __name__ == '__main__':
    if sys.argv[1] == 'rfit': run_rfit(int(os.environ.get('NJ', 3)))
    else: run_sidm()
