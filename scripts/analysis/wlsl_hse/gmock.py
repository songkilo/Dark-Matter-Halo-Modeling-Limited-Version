"""Grid mocks: WL g_t, SL (multi-radius or theta_E) and T(r) of one spherical halo per cluster, drawn from the model grids of family mt (node ks of the shape grid) with the real noise.
Truth cell (M, c) per cluster drawn from its own joint posterior.  Baryons as in the fit; hydrostatic factor ln f ~ N(ln 0.85, 0.15)."""
import numpy as np, acc_lib as A, mf, lib, multi_fit as MF, res_fit as R
class Gen:
    def __init__(self, Dt, mt, ks, hs):
        """hs: X-ray arrays of family mt for the real data (weights of the truth cells)"""
        self.D, self.mt, self.ks = Dt, mt, ks; dat = A.load(); self.w = []; self.X = {}
        for i, n in enumerate(Dt.names):
            l = Dt.Lwl[mt][i][..., ks] + Dt.sl(mt, i, 0)[..., ks]
            if hs['on'][i]: Q = hs['Q'][:, i][..., ks]; l = l - 0.5 * (Q[0] - 1.7 * Q[1] + 0.7225 * Q[2]); self.X[i] = (A.build(A.prof(dat, A.MAP[n], 0.05, 1.0)), np.load(A.CAC / f'{mf.F(n)}__{mt}__res.npz')['G'][:, :, ks].astype(float))
            l = np.where(np.isfinite(l), l, -np.inf); p = np.exp(l - l.max()).ravel(); self.w.append((p / p.sum(), l.shape))
    def draw(self, rng, f=None):
        """list per cluster: (g_t, SL data, T data dict or None, cell)"""
        out = []; D = self.D
        for i, n in enumerate(D.names):
            p, sh = self.w[i]; c = np.unravel_index(rng.choice(p.size, p=p), sh); d = D.Dm[self.mt][i]; pr = np.asarray(d['PR'][c[0], c[1], self.ks, 2], float)
            g = pr * (1 + mf.SIGM * rng.standard_normal()) + rng.multivariate_normal(np.zeros(len(pr)), d['C'])
            if i in D.multi: ok, _, C = MF.datacov(MF.BYNAME[n]); sl = D.TM[self.mt][n][c[0], c[1], self.ks, 0, 12][ok].astype(float) + rng.multivariate_normal(np.zeros(ok.sum()), C)
            else: th, e = d['thE'][:2]; sl = max(float(D.TB[self.mt][i][c[0], c[1], self.ks, 0, 12]) + np.hypot(e, lib.SIG_MOD * th) * rng.standard_normal(), 0.5)
            x = None
            if i in self.X: b, G = self.X[i]; x = dict(b); x['a'] = rng.multivariate_normal((np.exp(rng.normal(np.log(.85), .15)) if f is None else f) * G[c], b['C'])
            out.append((g, sl, x, c))
        return out
_G = {}
def like(Dt, m, dr, rmin=0.05):
    """L (WL+SL) and X-ray arrays of fit family m for one draw"""
    L = []; Q = None; N = Dt.N; c0 = np.zeros(N); on = np.zeros(N, bool)
    for i, (n, (g, sl, x, _)) in enumerate(zip(Dt.names, dr)):
        if i in Dt.multi: s = Dt.sl(m, i, 0, dvec=sl)
        else: o = Dt.Dm[m][i]['thE']; o2 = np.array(o, float); o2[0] = sl; Dt.Dm[m][i]['thE'] = o2; s = Dt.sl(m, i, 0); Dt.Dm[m][i]['thE'] = o
        L.append(lib.wl_loglike(Dt.Dm[m][i], g) + s)
        if x is not None:
            if (n, m) not in _G: _G[n, m] = np.load(A.CAC / f'{mf.F(n)}__{m}__res.npz')['G'].astype(float)
            q = R.quad(x, _G[n, m], x['r'] >= rmin - 1e-9)
            if Q is None: Q = np.zeros((3, N) + q[1].shape)
            Q[0, i], Q[1, i], Q[2, i], c0[i] = q; on[i] = True
    return np.array(L), dict(Q=Q, c0=c0, on=on)
