"""WL + multi-SL + resolved ACCEPT T(r) joint SIDM fit (reuses wlsl_hse/res_fit quadratic-form machinery). python sidm_xfit.py <variant> [nsteps]; variants: base (>=50 kpc) r100 (>=100 kpc) [+ _d19]
Q-forms are interpolated linearly in log sigma/m_eff between grid nodes (0.2 dex); hse factor as res_fit.HierR (5-node f, T_out analytic)."""
import sys, json, time, pathlib; HERE = pathlib.Path(__file__).parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[0] / 'wlsl_hse'))
import numpy as np, sidm_fit as SF, acc_lib as A, res_fit as R, mf, lib
from scipy.special import logsumexp
GH, GW, LGW = R.GH, R.GW, R.LGW; GSS = SF.GSS
def sidm_arrays(Dt, inv, o):
    """Q [3,N,nM,ny,ns], c0, on  (sidm cube)"""
    q = {}; dat = A.load(); shp = None
    for i, n in enumerate(Dt.names):
        if n not in A.MAP or (o.get('relaxed') and not inv.loc[n].relaxed): continue
        p = A.prof(dat, A.MAP[n], 0.05, 1.0); w = 1 - A.fnt14(p.rc.values, A.r200m(n, float(Dt.z[i]))) if o.get('nt14') else None; D = A.build(p, o.get('sigmod', 0.08), ntw=w); G = np.load(A.CAC / f'{mf.F(n)}__sidm__res.npz')['G'].astype(float) * (1 if w is None else w); sel = D['r'] >= o.get('rmin', 0.05) - 1e-9; q[i] = R.quad(D, G, sel)
        shp = G.shape[:4][:3]
    Q = np.zeros((3, Dt.N) + shp); c0 = np.zeros(Dt.N); on = np.zeros(Dt.N, bool)
    for i, (a, b, c, d0) in q.items(): Q[0, i], Q[1, i], Q[2, i] = a, b, c; c0[i] = d0; on[i] = True
    return dict(Q=Q, c0=c0, on=on)
class HSX(SF.HS):
    def __init__(self, z, L, hs, dlt=None, prior='free', bmean=0.2, bsd=0.1):
        super().__init__(z, L, dlt, prior); self.hs = hs; self.bmean, self.bsd = bmean, bsd; self.names += ['b0', 'sigb']; self.lo = np.append(self.lo, [-0.3, 0.01]); self.hi = np.append(self.hi, [0.7, 0.8]); self.k += 2
        self.on = hs['on']; self.idx = np.nonzero(self.on)[0]; self.cells = [np.nonzero((self.logE[n].max(-1) > np.log(1e-6)).ravel())[0] for n in self.idx]
    def qs(self, n, ix, ls):
        s = np.clip(ls + self.dlt[n], self.gss[0], self.gss[-1] - 1e-9); t = (s - self.gss[0]) / self.dg; k = int(t); f = t - k; out = []
        for a in range(3): Qa = self.hs['Q'][a, n]; out.append(((1 - f) * Qa[..., k] + f * Qa[..., k + 1]).ravel()[ix])
        return out
    def per_cluster(self, th):
        """same as per_cluster_ref below, with the compiled marginal of res_fit"""
        d = self._d(th); wM = mf.pop_w(GM, d['muM'], d['sM']); E = self.Es(d['ls'])
        f = np.clip(np.exp(np.log(1 - d['b0']) + d['sigb'] * GH), 0.05, 1.6); const = np.zeros(self.N)
        wy = self.wyfix if self.prior == 'd19' else mf.pop_w(self.gy, d['a'], d['sig'])[None, None]
        W = (E * wM[None, :, None] * wy).reshape(self.N, -1); v = W.sum(1)
        if not hasattr(self, '_q'): self._q = [[self.hs['Q'][a, n].reshape(-1, self.hs['Q'].shape[-1])[ix] for a in range(3)] for n, ix in zip(self.idx, self.cells)]
        for n, ix, q in zip(self.idx, self.cells, self._q):
            s = np.clip(d['ls'] + self.dlt[n], self.gss[0], self.gss[-1] - 1e-9); u = (s - self.gss[0]) / self.dg; k = int(u); w = u - k
            v[n], mx = R._marg(*[(1 - w) * a[:, k] + w * a[:, k + 1] for a in q], W[n][ix], f, LGW); const[n] = mx + self.hs['c0'][n]
        return np.log(np.maximum(v, 1e-300)) + self.mx + const
    def per_cluster_ref(self, th):
        d = self._d(th); wM = mf.pop_w(GM, d['muM'], d['sM']); E = self.Es(d['ls'])
        mu = np.log(1 - d['b0']); f = np.clip(np.exp(mu + d['sigb'] * GH), 0.05, 1.6); fz = np.ones(E.shape); const = np.zeros(self.N)
        for n, ix in zip(self.idx, self.cells):
            Q0, Q1, Q2 = self.qs(n, ix, d['ls']); ll = logsumexp(-0.5 * (Q0[:, None] - 2 * f * Q1[:, None] + f ** 2 * Q2[:, None]) + LGW, axis=1); ll = np.where(np.isfinite(ll), ll, -1e30); mx = ll.max()
            fn = np.zeros(E[n].size); fn[ix] = np.exp(ll - mx); fz[n] = fn.reshape(E[n].shape); const[n] = mx + self.hs['c0'][n]
        if self.prior == 'd19': wy = self.wyfix
        else: wy = mf.pop_w(self.gy[None, None], d['a'], d['sig']) * np.ones((self.N, len(GM), 1))
        v = np.einsum('nmy,nmy->nm', E * fz, wy); return np.log(np.maximum(v @ wM, 1e-300)) + self.mx + const
    def lp(self, th):
        if np.any(th < self.lo) or np.any(th > self.hi): return -np.inf
        d = self._d(th); pr = -0.5 * ((d['muM'] - 14.9) / 0.5) ** 2 - 0.5 * (d['sM'] / 0.5) ** 2 - 0.5 * (d['sig'] / 0.3) ** 2 - 0.5 * ((d['b0'] - self.bmean) / self.bsd) ** 2 - 0.5 * (d['sigb'] / 0.2) ** 2
        l = self.per_cluster(th).sum(); return float(l + pr) if np.isfinite(l) else -np.inf
GM = mf.GM
if __name__ == '__main__':
    if __import__('os').environ.get('AWL_PRIOR'): sys.path.insert(0, str(HERE.parents[0] / 'wlsl_hse')); import awl_b; awl_b.run_sidm(); sys.exit()   # A_WL nuisance hook: AWL_PRIOR='mu,sd' AWL_TAG=<tag>
    v = sys.argv[1]; ns = int(sys.argv[2]) if len(sys.argv) > 2 else 3000; o = dict(rmin=0.1) if 'r100' in v else {}; prior = 'd19' if 'd19' in v else 'free'; o.update(dict(nt14=True) if 'nt14' in v else {}); bm = 0.0 if 'nt14' in v else 0.2   # Nelson+14 f_nt, b0 ~ N(0, 0.1)
    nm = 'sidm_salp' if A.SALP else 'sidm'; Dt = SF.SData(nm); inv = A.H.inventory().set_index('cluster'); hs = sidm_arrays(Dt, inv, o); L = Dt.C(nm, int(A.SALP)); h = HSX(Dt.z, L, hs, None, prior, bmean=bm)   # SALP=1: Salpeter SL (sidm_salp, im=1) + Salpeter HSE (cache_salp)
    t0 = time.time(); chains, taus = [], []
    for sd in range(2): ch, tau = SF.fit(h, 5100 + sd, nw=40, nsteps=ns, burn=int(ns * 0.35)); chains.append(ch.astype(float)); taus.append(tau)
    cv = mf.convergence(chains, h.names, taus); flat = np.concatenate([c.reshape(-1, c.shape[-1]) for c in chains]); el, pk, _ = mf.loo_pointwise(h, flat, ndraw=600)
    out = dict(variant='X_' + v, n=Dt.N, nx=int(hs['on'].sum()), secs=time.time() - t0, rhat_max=float(cv.rhat.max()), kmax=float(pk.max()), elpd=float(el.sum()), b0=[float(np.percentile(flat[:, h.names.index('b0')], q)) for q in (16, 50, 84)]); out.update(SF.summ(flat, h.names))
    np.save(SF.OUTD / 'cache' / f'el_X_{v}_sidm.npy', el); json.dump(out, open(SF.OUTD / f'realX_{v}.json', 'w'), indent=1); print(out, flush=True)
