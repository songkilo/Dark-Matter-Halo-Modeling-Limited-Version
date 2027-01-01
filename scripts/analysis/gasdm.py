"""Gas/DM scale ratio: ln q_i = ln(s_gas,i / r_s,DM,i), hierarchical N(mu_q + b x_i, sigma_q^2). MOCKS ONLY.
Gas data: Poisson (multinomial) counts in 16 annuli (10 kpc .. rmax) of a beta-model SB profile, N_tot/rmax drawn from the real gas_fits table;
grid posterior over (ln r_c, beta) with FLAT interim prior (amplitude marginalised exactly) -> carries the r_c-beta degeneracy into the samples.
Scales: 'rc' (core radius) and 'rm2' = r_c*sqrt(2/(3 beta-2)) (radius where d ln rho/d ln r = -2; beta>2/3 enforced by the grid, beta in [0.70,1.60]).
Pair estimator: L_i = mean_{k,l} N(ln s_l - ln rs_k; mu, sigma) / (pi_s(s_l) pi_rs(rs_k)) (independent datasets -> product of posteriors)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.special import ndtr
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mockdm as MD, hier as Hh
ROOT = MD.ROOT; T = MD.T; LN10 = MD.LN10
LRC = np.arange(np.log(8.0), np.log(2500.0), 0.08); BG = np.arange(0.70, 1.601, 0.025); NB = 16
MU_Q, SIG_Q = np.log(0.45), 0.30
_g = {}


def gastab():
    if 'g' not in _g:
        g = pd.read_csv(ROOT / 'outputs/xray/gas_fits.csv'); g = g[(g.core_excised == 0) & (g.rc_kpc > 0) & (g.net_counts > 0)]
        _g['g'] = g[['net_counts', 'rmax_kpc', 'beta']].to_numpy(float)
    return _g['g']


def ann(rc, b, edges):
    """annulus-integrated beta-model SB shape (..., nb); rc kpc, edges kpc."""
    a = 3 * b - 0.5; x = (edges / rc[..., None]) ** 2; F = (1 + x) ** (1 - a[..., None]) / (1 - a[..., None]); return np.pi * rc[..., None] ** 2 * (F[..., 1:] - F[..., :-1])


def gas_post(counts, edges):
    """Exact grid posterior (flat in ln rc, beta) with 2x2 sub-nodes. Returns lrc, beta, weights (n,)."""
    RC, B = np.meshgrid(np.exp(LRC), BG, indexing='ij'); p = ann(RC, B, edges); p = np.maximum(p / p.sum(-1, keepdims=True), 1e-300)
    ll = (counts * np.log(p)).sum(-1); w = np.exp(ll - ll.max()); w /= w.sum(); LR, BB = np.meshgrid(LRC, BG, indexing='ij'); so = np.array([-0.25, 0.25])
    lrc = (LR[..., None, None] + 0.08 * so[:, None]).repeat(2, -1) if False else LR[..., None, None] + 0.08 * so[None, None, :, None] + 0 * so[None, None, None, :]
    b = BB[..., None, None] + 0.025 * so[None, None, None, :] + 0 * so[None, None, :, None]; ww = np.broadcast_to(w[..., None, None] / 4, lrc.shape)
    return lrc.ravel(), np.maximum(b.ravel(), 0.6701), ww.ravel()


def lrm2(lrc, b): return lrc + 0.5 * np.log(2 / (3 * b - 2))


def _prior_hist(v, bw=0.05):
    ed = np.arange(v.min() - 0.5, v.max() + 0.5, bw); h = np.histogram(v, ed)[0].astype(float); h = gaussian_filter1d(h, 1.0) + 1e-6 * h.max()
    return ed, h / h.sum() / bw


def pi_at(tab, x): ed, h = tab; return h[np.clip(np.digitize(x, ed) - 1, 0, len(h) - 1)]


def prior_rm2():
    if 'prm2' not in _g:
        rng = np.random.default_rng(5); n = 400000; lrc = rng.uniform(LRC[0] - .04, LRC[-1] + .04, n); b = rng.uniform(BG[0] - .0125, BG[-1] + .0125, n); b = np.maximum(b, 0.6701)
        _g['prm2'] = _prior_hist(lrm2(lrc, b))
    return _g['prm2']


def prior_rs(z):
    """density of ln rs [kpc] induced by flat (log10M in [14,15.8], log10 c in [0.1,1.3])."""
    rng = np.random.default_rng(6); n = 200000; M = rng.uniform(13.95, 15.85, n); lc = rng.uniform(0.075, 1.325, n)
    return _prior_hist(lnrs(M, lc * LN10, z))


def lnrs(logM, lnc, z):
    """ln r_s [kpc] = ln(r200/c); r200 from M200c = 200 rho_crit(z) (config.COSMO via profiles.rho_crit)."""
    r200 = (3 * 10 ** np.asarray(logM) / (4 * np.pi * 200 * np.vectorize(MD.T.P.rho_crit)(z))) ** (1 / 3); return np.log(r200 * 1000.0) - lnc


def gen_gas(mk, rng, q_spec=None):
    """truth q and gas data for the mock mk (DM truth M,lnc inside). q_spec: dict(mu, sig, b). Returns dict with samples & truth."""
    q_spec = q_spec or {}; N = mk['N']; K = None; mu, sg, bz = q_spec.get('mu', MU_Q), q_spec.get('sig', SIG_Q), q_spec.get('b', 0.0)
    x = np.log((1 + mk['z']) / 1.3); lnq = mu + bz * x + q_spec.get('dm', 0.0) * np.where(mk['lit'] > np.median(mk['lit']), 0.5, -0.5) + sg * rng.standard_normal(N); rs_t = np.exp(lnrs(mk['M'], mk['lnc'], mk['z'])); rc_t = np.exp(lnq) * rs_t
    gt = gastab(); row = gt[rng.integers(0, len(gt), N)]; beta_t = np.clip(row[:, 2], 0.72, 1.3); ntot = np.clip(row[:, 0], 1500, 3e5)
    rmax = np.clip(row[:, 1], 600, 1500); out = dict(lrc=[], lrm2=[], w=[], x=x, lnq=lnq, beta_t=beta_t, rc_t=rc_t)
    for i in range(N):
        e = np.exp(np.linspace(np.log(10.0), np.log(rmax[i]), NB + 1)); lam = ann(np.array([min(rc_t[i], 2400.0)]), np.array([beta_t[i]]), e)[0]
        cnt = rng.multinomial(int(ntot[i]), lam / lam.sum()); lrc, b, w = gas_post(cnt, e); out['lrc'].append(lrc); out['lrm2'].append(lrm2(lrc, b)); out['w'].append(w)
    out['lnq_m2'] = lnq + 0.5 * np.log(2 / (3 * beta_t - 2)); return out


XB = np.arange(0.0, 10.0, Hh.BW)            # ln(kpc) grid for 1-D histograms (centres on multiples of BW)
XE = np.append(XB - Hh.BW / 2, XB[-1] + Hh.BW / 2)


def _xcorr(hs, hr):
    """P(y=s-r) on Hh.CEN from 1-D histograms on XB (lag grid exact)."""
    c = np.correlate(hs, hr, 'full'); lag = np.arange(-(len(hr) - 1), len(hs)); ok = np.abs(lag) <= 300; out = np.zeros(len(Hh.CEN)); out[lag[ok] + 300] = c[ok]; return out


def pair_hist_pop(gs, ps, z, kind, dlt, sig, ref):
    """Histograms of y = ln s - ln rs, with the DM sample weighted by the population prior N(ln c; ln c_sim(M,z)+dlt, sig) (flat interim prior in (logM, ln c)).
    Needed because DM-only shear leaves ln r_s nearly unconstrained per cluster (sd ~0.8): a flat nuisance prior leaks the prior box (bias ~ -0.2 in mocks)."""
    N = len(z); H = np.zeros((N, len(Hh.CEN))); s_all = gs['lrc'] if kind == 'rc' else gs['lrm2']; tab = prior_rm2() if kind == 'rm2' else None
    for i in range(N):
        mu_c = MD.csim.ln_csim(ps['M'][i], z[i], ref) + dlt; w = np.exp(-0.5 * ((ps['lnc'][i] - mu_c) / sig) ** 2); a = (ps['lo'][i] - mu_c) / sig; w = w / np.maximum(ndtr(a + ps['W'][i] / sig) - ndtr(a), 1e-12)      # population truncated to the c grid, normalised
        lr = lnrs(ps['M'][i], ps['lnc'][i], z[i]); hr = np.histogram(lr, XE, weights=w * ps['w'][i])[0]
        v = gs['w'][i] if tab is None else gs['w'][i] / pi_at(tab, s_all[i]); hs = np.histogram(s_all[i], XE, weights=v)[0]
        H[i] = _xcorr(hs, hr)
    return H / np.maximum(H.sum(1, keepdims=True), 1e-300)
