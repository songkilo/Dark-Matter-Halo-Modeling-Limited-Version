"""Hierarchical estimators on histogrammed pair/sample residuals (importance weights 1/pi_int folded into the histograms).
DM-vs-sim:  r_ik = ln c_ik - ln c_sim(M_ik,z_i) ; model r ~ N(Delta_g + shifts, sigma^2) ; L_i = mean_k N(r_ik).
Gas/DM:     y_lk = ln s_l - ln rs_k (gas scale sample l, DM r_s sample k), weights v_l w_k = 1/(pi_gas pi_rs); model y ~ N(mu_g + b x_i, sigma^2).
Likelihood evaluated via histograms (bin 0.01, error O(bin^2/sigma^2) <1e-2 for sigma>=0.05). Flat priors on Delta/mu, sigma in [0.02,0.8], b in [-4,4]."""
import numpy as np
from scipy.special import logsumexp, ndtr
BW = 0.01; CEN = np.arange(-300, 301) * BW; EDG = np.append(CEN - BW / 2, CEN[-1] + BW / 2)   # bin centres on multiples of BW (so lag differences map exactly)
SIGS = np.linspace(0.03, 0.8, 32); LOB = 0.04; NDRAW = 32; _KN = {}      # NDRAW: (Delta, sigma) draws averaged for q (6 draws leave +-0.02 noise in q); bin of the lower c-grid edge


def hist_rows(Y, W=None):
    """Y (N,n) values, W (N,n) weights -> normalised histograms (N,nb).  (Exact-grid weights: no sampling noise.)"""
    N = len(Y); H = np.zeros((N, len(CEN)))
    for i in range(N):
        H[i] = np.histogram(Y[i].ravel(), EDG, weights=None if W is None else W[i].ravel())[0]
    return H / np.maximum(H.sum(1, keepdims=True), 1e-300)


def logL_grid(H, mus):
    """(N, nsig, nmu): log sum_b H_ib N(CEN_b; mu, sig)."""
    out = np.empty((len(H), len(SIGS), len(mus)))
    key = (mus[0], mus[-1], len(mus))
    if _KN.get('key') != key: _KN.update(key=key, K=[np.exp(-0.5 * ((CEN[:, None] - mus[None]) / s) ** 2) / (np.sqrt(2 * np.pi) * s) for s in SIGS])      # kernels of the last mu grid are kept
    for j in range(len(SIGS)): out[:, j] = np.log(np.maximum(H @ _KN['K'][j], 1e-300))
    return out


class Resid:
    """DM-vs-sim residual histograms of N clusters. The c grid is finite, so the Gaussian population in r is truncated to [lo, lo+W] and normalised there
    (lo = lower grid edge minus ln c_sim, depends on M, z and, for beta, on the shape). Rows: (cluster own, edge lo) -> h[row, bin]; Delta = mean of the truncated population."""
    def __init__(self, h, own, lo, W, N): self.h, self.own, self.lo, self.W, self.N = h, own, lo, W, N; self._c = {}
    def __len__(self): return self.N
    def __getitem__(self, idx):
        idx = np.arange(self.N)[idx]; k = [np.flatnonzero(self.own == i) for i in idx]; j = np.concatenate(k); return Resid(self.h[j], np.repeat(np.arange(len(idx)), [len(a) for a in k]), self.lo[j], self.W, len(idx))
    def logL(self, mus):
        """(N,nsig,nmu) log-likelihood for centre mu and width sigma, and the mean of the truncated population"""
        key = (mus[0], mus[-1], len(mus))
        if key in self._c: return self._c[key]
        LL = np.empty((self.N, len(SIGS), len(mus))); MT = np.empty_like(LL); st = np.searchsorted(self.own, np.arange(self.N)); hw = self.h.sum(1)[:, None]
        for j, s in enumerate(SIGS):
            Kn = np.exp(-0.5 * ((CEN[:, None] - mus[None]) / s) ** 2) / (np.sqrt(2 * np.pi) * s); a = (self.lo[:, None] - mus) / s; b = a + self.W / s; Z = np.maximum(ndtr(b) - ndtr(a), 1e-12)
            LL[:, j] = np.log(np.maximum(np.add.reduceat(self.h @ Kn / Z, st), 1e-300))
            MT[:, j] = np.add.reduceat(hw * (mus + s * (np.exp(-0.5 * a * a) - np.exp(-0.5 * b * b)) / np.sqrt(2 * np.pi) / Z), st)
        self._c[key] = LL, MT; return LL, MT


def _on_grid(v, p, x):
    """pdf on the grid x from probabilities p at values v (linear deposit)"""
    t = np.clip((v.ravel() - x[0]) / (x[1] - x[0]), 0, len(x) - 1 - 1e-9); i = t.astype(int); f = t - i; p = p.ravel(); return np.bincount(i, p * (1 - f), len(x)) + np.bincount(i + 1, p * f, len(x))


def fit_groups(H, grp, lo=-1.0, hi=1.0, step=0.01):
    """Per-group mean Delta_g with shared sigma. Returns dict(mus, post_sig, post_g (list of pdf over mus, marginalised over sigma), groups)."""
    mus = np.arange(lo, hi + step / 2, step); LL, MT = H.logL(mus) if isinstance(H, Resid) else (logL_grid(H, mus), None); gs = sorted(set(grp)); lg = []
    for g in gs: lg.append(LL[grp == g].sum(0))          # (nsig,nmu)
    lsig = sum(logsumexp(l, axis=1) for l in lg); psig = np.exp(lsig - lsig.max()); psig /= psig.sum()
    pg = []
    for g, l in zip(gs, lg):
        a = np.exp(l - logsumexp(l, axis=1, keepdims=True)); p = (psig[:, None] * a).sum(0) if MT is None else _on_grid(MT[grp == g].mean(0), psig[:, None] * a, mus); pg.append(p / p.sum())
    return dict(mus=mus, psig=psig, pg=pg, groups=gs)


def q(p, x, a): return float(np.interp(a, np.cumsum(p) / p.sum(), x))


def summ(p, x):
    m = (p * x).sum() / p.sum(); sd = np.sqrt((p * (x - m) ** 2).sum() / p.sum()); return dict(mean=m, sd=sd, lo68=q(p, x, 0.16), hi68=q(p, x, 0.84), lo95=q(p, x, 0.025), hi95=q(p, x, 0.975), med=q(p, x, 0.5))


def sig_summ(psig): return float((psig * SIGS).sum())


def conv_prior(p, x, mu_s, s_s, ns=200001, rng=None):
    """posterior pdf of Delta = Delta_eff - sum_j delta_j, delta_j~N(mu_j,s_j): returns pdf on same grid (exact Gaussian convolution)."""
    mu, s = float(np.sum(mu_s)), float(np.sqrt(np.sum(np.square(s_s))))
    if s == 0 and mu == 0: return p
    xs = x - mu; step = x[1] - x[0]
    if s > 0:
        kx = np.arange(-6 * s, 6 * s + step / 2, step); k = np.exp(-0.5 * (kx / s) ** 2); k /= k.sum(); pp = np.convolve(p, k, mode='same')
    else: pp = p
    return np.interp(x, xs, pp, left=0, right=0)


def fit_slope(H, xcov, bgrid=np.arange(-4, 4.01, 0.1), mus=np.arange(-1.5, 1.5001, 0.02)):
    """Exploratory: mu + b*x_i (flat priors on mu,b,sigma). Returns (bgrid, posterior pdf of b marginalised over mu,sigma)."""
    mf = np.arange(-4.5, 4.5001, 0.01); LL = logL_grid(H, mf); tot = np.zeros((len(SIGS), len(bgrid), len(mus)))
    for ib, b in enumerate(bgrid):
        for i in range(len(H)):
            t = (mus + b * xcov[i] - mf[0]) / 0.01; i0 = np.clip(np.floor(t).astype(int), 0, len(mf) - 2); fr = np.clip(t - i0, 0, 1)
            tot[:, ib] += LL[i][:, i0] * (1 - fr) + LL[i][:, i0 + 1] * fr
    lb = logsumexp(tot, axis=(0, 2)); pb = np.exp(lb - lb.max()); return bgrid, pb / pb.sum()


def dm_joint(H, lo=-1.0, hi=1.0, step=0.01):
    """Joint posterior grid over (sigma, Delta) for a single group (flat priors). Returns (post[nsig,nmu], mus); Delta is the centre of the truncated Gaussian here (input of draw_hyper)."""
    mus = np.arange(lo, hi + step / 2, step); l = (H.logL(mus)[0] if isinstance(H, Resid) else logL_grid(H, mus)).sum(0); p = np.exp(l - l.max()); return p / p.sum(), mus


def resid_hist(ps, z, ref):
    """DM-vs-sim residual histograms r = ln c - ln c_sim(M,z) from node posteriors."""
    import csim
    cs = csim.ln_csim(ps['M'], np.asarray(z)[:, None], ref); N = len(cs); r = ps['lnc'] - cs; b = np.round((ps['lo'] - cs) / LOB).astype(int); hs, own, lo = [], [], []
    for i in range(N):
        k = ps['w'][i] > 1e-9 * ps['w'][i].max(); u, iv = np.unique(b[i][k], return_inverse=True); h = np.zeros((len(u), len(CEN))); j = np.round((r[i][k] - CEN[0]) / BW).astype(int); ok = (j >= 0) & (j < len(CEN)); np.add.at(h, (iv[ok], j[ok]), ps['w'][i][k][ok])
        hs.append(h / h.sum()); own.append(np.full(len(u), i)); lo.append(u * LOB)
    W = float(ps['W'][0]); assert np.allclose(ps['W'], W); return Resid(np.concatenate(hs), np.concatenate(own), np.concatenate(lo), W, N)


def draw_hyper(post, mus, n, rng):
    """n (Delta, sigma) draws (systematic resampling of the joint grid)."""
    c = np.cumsum(post.ravel()); ii = np.minimum(np.searchsorted(c, (np.arange(n) + rng.random()) / n * c[-1]), post.size - 1); js, jm = np.unravel_index(ii, post.shape)
    return mus[jm] + 0.01 * (rng.random(n) - 0.5), SIGS[js] * (1 + 0.02 * (rng.random(n) - 0.5))
