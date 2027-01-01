"""Joint WL + multi-SL + resolved-ACCEPT T(r) forward-model fit. python res_fit.py <variant>... -> outputs/analysis/wlsl_hse/rfit_<variant>.json
T_i = v_i T_out + f G_i[M_true], f=(1-b_i) ln-normal(ln(1-b0), sigb), T_out marginalised analytically; noise C (res_lib.build). 5-node Gauss-Hermite over b_i."""
import sys, json, warnings; warnings.filterwarnings('ignore')
import numpy as np, acc_lib as A, mf, lib, multi_fit as MF, hse_fit as F
from scipy.special import logsumexp
GH, GW = np.polynomial.hermite_e.hermegauss(5); GW = GW / GW.sum(); LGW = np.log(GW)
VAR = {'base': {}, 'r100': dict(rmin=0.1), 'relaxed': dict(relaxed=True), 'relaxed_r100': dict(relaxed=True, rmin=0.1), 'nt': dict(nt=True), 'nt_r100': dict(nt=True, rmin=0.1), 'b10': dict(bmean=0.1), 'b30': dict(bmean=0.3),
       'xonly': dict(xonly=True), 'xonly_r100': dict(xonly=True, rmin=0.1), 'xonly_relaxed': dict(xonly=True, relaxed=True), 'r150': dict(rmin=0.15), 'sm15': dict(sigmod=0.15), 'sm04': dict(sigmod=0.04),
       'nt14': dict(nt14=True, bmean=0.0, bsd=0.1), 'nt14_r100': dict(nt14=True, bmean=0.0, bsd=0.1, rmin=0.1), 'nt14_b20': dict(nt14=True), 'wlscale': {}, 'zit4': {}, 'boost': {}, 'salp': {}, 'floor15': {}, 'thE09': {}, 'wlscale_r100': dict(rmin=0.1), 'zit4_r100': dict(rmin=0.1)}  # wlscale/zit4: set WL_SCALE / SL_THE_ONLY env
def quad(d, G, sel):
    """Q0,Q1,Q2 [cells] for data d, cube G [nM,ny,ns,nb], selected bins (independent temperatures only, A.thin)"""
    sel = A.thin(d, sel)
    Ci = np.linalg.inv(d['C'][np.ix_(sel, sel)]); a = d['a'][sel]; g = np.where(np.isfinite(G[..., sel]), G[..., sel], 1e3); Cg = g @ Ci
    return a @ Ci @ a, Cg @ a, np.einsum('...i,...i->...', Cg, g), -0.5 * np.linalg.slogdet(d['C'][np.ix_(sel, sel)])[1] - 0.5 * sel.sum() * np.log(2 * np.pi)
def refine(a, k):
    """predictions a [nM, ny, ns, ...] interpolated linearly to k intervals per step of the shape grid (interpolating ln L itself would lower it between the nodes)"""
    if k == 1: return a
    n = a.shape[2]; x = np.linspace(0, n - 1, (n - 1) * k + 1); i = np.minimum(x.astype(int), n - 2); f = (x - i).reshape((-1,) + (1,) * (a.ndim - 3)); lo, hi = a[:, :, i], a[:, :, i + 1]
    return np.where(f == 0, lo, np.where(f == 1, hi, (1 - f) * lo + f * hi)).astype(a.dtype)      # nodes kept exactly, also next to undefined cells
def arrays(Dt, inv, model, o):
    N = Dt.N; q = {}; shp = None; dat = A.load()
    for i, n in enumerate(Dt.names):
        r = inv.loc[n]
        if n not in A.MAP or (o.get('relaxed') and not r.relaxed) or n in o.get('drop', ()): continue
        p = A.prof(dat, A.MAP[n], 0.05, 1.0); w = 1 - A.fnt14(p.rc.values, A.r200m(n, float(Dt.z[i]))) if o.get('nt14') else None
        D = A.build(p, o.get('sigmod', 0.08), ntw=w); G = np.load(A.CAC / f'{mf.F(n)}__{model}__res{"nt" if o.get("nt") and model in ("nfw", "gnfw") else ""}.npz')['G'].astype(float)
        G = refine(G, o.get('fine', 1))
        if w is not None: G = G * w                               # fixed-shape Nelson+14 thermal fraction on each T_i row (no free amplitude)
        sel = D['r'] >= o.get('rmin', 0.05) - 1e-9; q[i] = quad(D, G, sel)
        if shp is None: shp = G.shape[:3]
    Q = np.zeros((3, N) + shp); c0 = np.zeros(N); on = np.zeros(N, bool)
    for i, (a, b, c, d0) in q.items(): Q[0, i], Q[1, i], Q[2, i] = a, b, c; c0[i] = d0; on[i] = True
    return dict(Q=Q, c0=c0, on=on)
import numba as nb
@nb.njit(cache=True, fastmath=False)
def _marg(Q0, Q1, Q2, W, f, lgw):
    """log sum_cells W exp(ll), ll = logsumexp_k(-0.5(Q0 - 2 f_k Q1 + f_k^2 Q2) + lgw_k); overflow-safe (max of ll over cells factored out)"""
    n, K = Q0.size, f.size; ll = np.empty(n); mx = -np.inf
    for i in range(n):
        m = -np.inf; e = np.empty(K)
        for k in range(K):
            e[k] = -0.5 * (Q0[i] - 2 * f[k] * Q1[i] + f[k] * f[k] * Q2[i]) + lgw[k]
            if e[k] > m: m = e[k]
        s = 0.0
        for k in range(K): s += np.exp(e[k] - m)
        ll[i] = m + np.log(s)
        if not np.isfinite(ll[i]): ll[i] = -1e30
        if ll[i] > mx: mx = ll[i]
    v = 0.0
    for i in range(n): v += W[i] * np.exp(ll[i] - mx)
    return v, mx
@nb.njit(cache=True, fastmath=False)
def _marg_fast(Q0, Q1, Q2, W, EU, umx, f, gw):
    """same sum as _marg in units exp(umx); a cell is skipped when its upper bound W EU (EU = exp(max_f ll - umx)) is below 1e-13 of the running sum"""
    v = 0.0
    for i in range(Q0.size):
        if W[i] * EU[i] <= 1e-13 * v: continue
        s = 0.0
        for k in range(f.size): s += gw[k] * np.exp(-0.5 * (Q0[i] - 2 * f[k] * Q1[i] + f[k] * f[k] * Q2[i]) - umx)
        v += W[i] * s
    return v
class HierR(F.HierH):
    def __init__(self, m, z, L, hs, bmean=0.2, bsd=0.1):
        mf.Hier.__init__(self, m, z, L, False); self.hs = hs; self.bmean, self.bsd = bmean, bsd; self.names += ['b0', 'sigb']; self.lo = np.append(self.lo, [-0.3, 0.01]); self.hi = np.append(self.hi, [0.7, 0.8]); self.k += 2
        self.on = hs['on']; self.idx = np.nonzero(self.on)[0]; self.cells = [np.nonzero((self.E[n] > 1e-6).ravel())[0] for n in self.idx]
    def prep(self, Q):
        """per T(r) cluster: quadratic form on the cells in use, upper bound exp(max_f ll - um), cell indices; sorted by the bound times the lensing likelihood, largest first"""
        qs, us, cs = [], [], []
        for n, ix in zip(self.idx, self.cells):
            q = [Q[a, n].ravel()[ix] for a in range(3)]
            with np.errstate(all='ignore'): u = -0.5 * (q[0] - np.where(q[2] > 0, q[1] ** 2 / q[2], 0.0))
            ok = np.isfinite(u) & np.isfinite(q[1]) & np.isfinite(q[2]); o = np.argsort(-np.where(ok, u, -np.inf) - np.log(np.maximum(self.E[n].ravel()[ix], 1e-300)), kind='stable'); o = o[ok[o]]
            um = float(u[o].max()); cs.append(ix[o]); qs.append(tuple(np.ascontiguousarray(x[o]) for x in q)); us.append((np.exp(u[o] - um), um))
        return qs, us, cs
    def per_cluster(self, th):
        """same as HierH.per_cluster with hse_factor below (checked to 1e-9), compiled inner loop"""
        d = self._d(th); GM_ = F.GM; wM = mf.pop_w(GM_, d['muM'], d['sM'])
        wy = mf.pop_w(self.gy, d['a'], d['sig'])
        ws = mf.pop_w(self.gs, d['s0'], d['ss']) if self.gs is not None else np.ones(1)
        W = (wM[:, None, None] * wy[None, :, None] * ws[None, None, :]).ravel(); hs = self.hs
        if not hasattr(self, '_q'): self._q, self._u, self.cells = self.prep(hs['Q'])
        f = np.clip(np.exp(np.log(1 - d['b0']) + d['sigb'] * GH), 0.05, 1.6); E = self.E.reshape(self.N, -1); v = E @ W; const = np.zeros(self.N)
        for n, ix, q, (eu, um) in zip(self.idx, self.cells, self._q, self._u):
            w = E[n][ix] * W[ix]; v[n] = _marg_fast(*q, w, eu, um, f, GW); mx = um
            if not v[n] > 1e-250: v[n], mx = _marg(*q, w, f, LGW)      # extreme population parameters: overflow-safe version
            const[n] = mx + hs['c0'][n]
        return np.log(np.maximum(v, 1e-300)) + self.mx + const
    def hse_factor(self, d):
        hs = self.hs; mu = np.log(1 - d['b0']); f = np.clip(np.exp(mu + d['sigb'] * GH), 0.05, 1.6); fz = np.zeros(self.E.shape[:4]); const = np.zeros(self.N); fz[~self.on] = 1.0
        for n, ix in zip(self.idx, self.cells):
            Q0, Q1, Q2 = hs['Q'][0, n].ravel()[ix], hs['Q'][1, n].ravel()[ix], hs['Q'][2, n].ravel()[ix]
            ll = logsumexp(-0.5 * (Q0[:, None] - 2 * f * Q1[:, None] + f ** 2 * Q2[:, None]) + LGW, axis=1); ll = np.where(np.isfinite(ll), ll, -1e30); mx = ll.max(); fz[n].ravel()[ix] = np.exp(ll - mx); const[n] = mx + hs['c0'][n]
        return fz, const
def job(m, z, L, hs, o, sd, nsteps, burn):
    h = HierR(m, z, L, hs, o.get('bmean', 0.2), o.get('bsd', 0.1)); ch, lp, tau = mf.run_emcee(h, 6100 + sd + 7 * lib.MODELS.index(m), nw=40, nsteps=nsteps, burn=burn); return m, sd, ch.astype(np.float32), tau
def run(Dt, inv, tag, o, models=lib.MODELS, nsteps=4000, burn=1300, nj=8):
    tag = tag + mf.MSUF      # miscentring sensitivity (MISC_TAG): separate outputs
    from joblib import Parallel, delayed
    N = Dt.N; L = {m: Dt.C(m, int(A.SALP)) for m in models}   # SALP=1: Salpeter BCG in SL (im=1); X-ray cubes from cache_salp
    if o.get('xonly'): L = {m: np.where(np.isfinite(L[m]), 0.0, -np.inf) for m in models}
    hs = {m: arrays(Dt, inv, m, o) for m in models}
    res = Parallel(n_jobs=nj)(delayed(job)(m, Dt.z, L[m], hs[m], o, sd, nsteps, burn) for m in models for sd in range(2)); pw = {}; hy = {}
    for m in models:
        r = [x for x in res if x[0] == m]; h = HierR(m, Dt.z, L[m], hs[m], o.get('bmean', 0.2), o.get('bsd', 0.1)); chains = [x[2].astype(float) for x in r]; cv = mf.convergence(chains, h.names, [x[3] for x in r])
        flat = np.concatenate([c.reshape(-1, c.shape[-1]) for c in chains]); el, pk, _ = mf.loo_pointwise(h, flat); pw[m] = (el, pk); hy[m] = (h.names, flat, cv)
    out = dict(tag=tag, opts=o, n_x=int(hs[models[0]]['on'].sum()), models={}); z0 = float(np.median(Dt.z)); ref = 'gnfw' if 'gnfw' in models else models[0]; on = hs[models[0]]['on']
    for m in models:
        names, flat, cv = hy[m]; d = (pw[m][0] - pw[ref][0]); e = dict(elpd=float(pw[m][0].sum()), d_vs_gnfw=float(d.sum()), se=float(np.sqrt(N * d.var(ddof=1))) if m != ref else 0.0, kmax=float(pw[m][1].max()), rhat=float(cv.rhat.max()))
        q = lambda x: [float(np.percentile(x, p)) for p in (16, 50, 84)]; e['b0'] = q(flat[:, names.index('b0')]); e['sigb'] = q(flat[:, names.index('sigb')]); e.update(F.popstats(m, names, flat, z0)); out['models'][m] = e
        if m == 'gnfw': np.savez_compressed(A.CAC / f'rfit_{tag}.npz', flat=flat[::5].astype(np.float32))
    json.dump(out, open(A.OUTD / f'rfit_{tag}.json', 'w'), indent=1)
    print(tag, {m: (round(e['d_vs_gnfw'], 1), round(e['se'], 1), round(e['kmax'], 2), round(e['rhat'], 3), e.get('gamma'), e['rm2']) for m, e in out['models'].items()}, flush=True)
if __name__ == '__main__':
    if __import__('os').environ.get('AWL_PRIOR'): import awl_b; awl_b.run_rfit(int(__import__('os').environ.get('NJ', 3))); sys.exit()   # A_WL nuisance hook: AWL_PRIOR='mu,sd' AWL_TAG=<tag>
    Dt = MF.Data(); inv = A.H.inventory().set_index('cluster')
    for v in sys.argv[1:]: run(Dt, inv, v, VAR[v], lib.MODELS if v in ('wlscale', 'zit4', 'boost', 'salp', 'floor15', 'thE09', 'base', 'r100', 'relaxed', 'relaxed_r100', 'nt14', 'nt14_r100', 'nt14_b20') else ['nfw', 'gnfw'], nj=int(__import__('os').environ.get('NJ', 5)))
