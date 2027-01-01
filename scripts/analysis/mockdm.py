"""Mock generation + per-cluster posterior sampling for the DM-vs-sim and gas/DM analyses (MOCKS ONLY; no real shear is read).
Reuses relscan (common flat-prior grids, cached cubes), power_tests (real covariances/baryon components templates) and forward_total.
Per mock: N=54 template clusters (real z, lit mass, covariance, gas/star components); truth M200=lit+0.25 N(0,1) (spec sM);
ln c = ln c_sim(M,z) + Delta_true + sel_true + sigma_true N(0,1); shear = forward_total prediction + noise from cl.C.
Per-cluster posterior = grid posterior on (log10 M200 [14,15.8], log10 c [0.1,1.3], [alpha]) with FLAT interim prior, K systematic draws + uniform cell jitter.
Flat interim prior in (logM, ln c) => the hierarchical weight 1/pi is constant (box edges: documented caveat)."""
import os, sys, copy, zlib
os.environ['RELSCAN_MODE'] = 'common'
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
for p in ('scripts/analysis', 'scripts/relations/relscan', 'scripts/relations', 'scripts/model', 'scripts'): sys.path.insert(0, str(ROOT / p))
import relscan as RS, power_tests as PI, forward_total as T, csim
LN10 = np.log(10)
SIG_TRUE = 0.25          # intrinsic scatter in ln c (0.11 dex)
SEL_REF = {'nfw': 'diemer19', 'einasto': 'ludlow16'}


def init(jobs=1):
    cls, cub = RS.init(jobs); PI._G['cls'] = cls; return cls, cub


def pr_mis(cl, M, c, sh, model, f=0.25, sig=0.1):
    return T.predict(cl, dict(logM200=M, c=c, shape=sh, b2h_scale=0, f_mis=f, sig_off=sig), model)


def variant_cube(cl, model, kind):
    """prediction cube on the common grid for a fit-model variant. kind: gas+/gas- (+-1 sigma gas norm, rank-1 error), tilt+/tilt- (gas DS x (R/0.5)^+-0.3 ~ delta-beta=+-0.1)."""
    c = copy.copy(cl)
    if kind in ('gas+', 'gas-'): s = 1 if kind == 'gas+' else -1; c.ds_gas = cl.ds_gas + s * cl.eg / cl.sc
    elif kind in ('tilt+', 'tilt-'): s = 0.3 if kind == 'tilt+' else -0.3; c.ds_gas = cl.ds_gas * (cl.R / 0.5) ** s
    else: raise ValueError(kind)
    return RS.build(c, model)[0]


_VC = {}
def get_variant(cls, idx, model, kind):
    k = (idx, model, kind)
    if k not in _VC: _VC[k] = variant_cube(cls[idx], model, kind)
    return _VC[k]


def gen(seed, spec):
    """spec: dict(model='nfw'|'einasto', delta=float or (d_lo,d_hi) split at median M, sel=0.0 (true selection shift in ln c), sig=SIG_TRUE,
    mis=False (truth miscentred f=.25,sig=.1 Mpc), mtrue=0.0, N=54, ref=None). Returns dict of truth + data."""
    cls, cub = init(); rng = np.random.default_rng(zlib.crc32(f"{spec.get('model','nfw')}{seed}{spec.get('N',54)}".encode())); N = spec.get('N', 54)
    idx = PI.sample_idx(len(cls), N, rng); cl_ = [cls[i] for i in idx]; model = spec.get('model', 'nfw')
    z = np.array([c.z for c in cl_]); lit = np.array([c.lit for c in cl_]); M = lit + spec.get('moff', 0.0) + spec.get('sM', 0.25) * rng.standard_normal(N)
    d = spec.get('delta', 0.0); d = np.where(lit > np.median(lit), d[1], d[0]) if isinstance(d, (tuple, list)) else np.full(N, float(d))
    ref = spec.get('ref') or SEL_REF.get(model, 'diemer19'); truth_al = spec.get('alpha')
    lnc = csim.ln_csim(M, z, ref) + d + spec.get('sel', 0.0) + spec.get('sig', SIG_TRUE) * rng.standard_normal(N)
    lnc = np.clip(lnc, 0.12 * LN10 + 0.02, 1.28 * LN10 - 0.02)
    sh = np.clip(rng.normal(truth_al or 0.2, 0.04 if truth_al is None else 0.02, N), 0.08, 0.44) if model == 'einasto' else [None] * N   # model='burkert'/'nfw': shape None
    f = (lambda c, i: pr_mis(c, M[i], np.exp(lnc[i]), sh[i], model)) if spec.get('mis') else (lambda c, i: PI.pr(c, M[i], np.exp(lnc[i]), sh[i], model))
    g = [(1 + spec.get('mtrue', 0.0)) * f(c, i) + PI.noise(c, rng) for i, c in enumerate(cl_)]
    return dict(idx=idx, cl=cl_, z=z, lit=lit, M=M, lnc=lnc, d=d, sh=sh, g=g, rng=rng, model=model, N=N)


SUBM = np.array([-0.25, 0.25]) * 0.1; SUBC = np.array([-0.375, -0.125, 0.125, 0.375]) * 0.05     # sub-cell offsets (cell widths 0.1 dex in M, 0.05 dex in log c)


def posterior(mk, variant=None, mfit=0.0, mprior=0.3, model=None, shape_prior=None):
    """EXACT grid posterior (flat interim prior in (log10M, log10 c); shape marginalised flat) with uniform within-cell sub-nodes (2 in M x 4 in log c).
    Returns node arrays (N,n): M [log10], lnc, w (normalised weights). variant in {None,'gas+','gas-','tilt+','tilt-'}; mfit = fixed fitted multiplicative bias m;
    mprior: sd of the external literature-mass prior N(lit, mprior) (kept in the posterior, NOT divided out; None/0 = flat)."""
    cls, cub = init(); model = model or mk['model']; Ms, Cs, Ws, LZ = [], [], [], []
    for i, (ci, c) in enumerate(zip(mk['idx'], mk['cl'])):
        Pr, NV = cub[(ci, model)]
        if variant: Pr = get_variant(cls, ci, model, variant)
        Pr = Pr * (1 + mfit); r = mk['g'][i] - Pr; ll = np.nan_to_num(-0.5 * np.einsum('...b,bc,...c->...', r, c.Cinv, r), nan=-1e30)
        M3, C3 = NV['M'], NV['c']; nM, nc = M3.shape[:2]
        if mprior: ll = ll - 0.5 * ((M3 - mk['lit'][i]) / mprior) ** 2
        from scipy.special import logsumexp as _lse
        if shape_prior is not None and ll.shape[2] > 1:     # Gaussian population prior on the shape, normalised over the shape grid (flat when None)
            lps = -0.5 * ((NV['shape'] - shape_prior[0]) / shape_prior[1]) ** 2; ll = ll + lps - _lse(lps[0, 0])
        else: ll = ll - np.log(ll.shape[2])
        LZ.append(_lse(ll) - np.log(ll.shape[0] * ll.shape[1]))   # log evidence, flat prior on (M,c) boxes (same volume for all models), normalised shape prior
        if ll.shape[2] > 1: ll = ll
        if ll.ndim == 3: m = ll.max(2); ll = m + np.log(np.exp(ll - m[..., None]).sum(2))       # marginalise shape (flat)
        Mn, Cn = M3[:, :, 0], C3[:, :, 0]
        w = np.exp(ll - ll.max()); w = w / w.sum()
        Mx = (Mn[..., None, None] + SUBM[:, None]).repeat(len(SUBC), -1) if False else (Mn[:, :, None, None] + SUBM[None, None, :, None] + 0 * SUBC[None, None, None, :])
        Cx = Cn[:, :, None, None] + 0 * SUBM[None, None, :, None] + SUBC[None, None, None, :]; Wx = np.broadcast_to(w[:, :, None, None], Mx.shape) / (len(SUBM) * len(SUBC))
        Ms.append(Mx.ravel()); Cs.append(Cx.ravel() * LN10); Ws.append(Wx.ravel())
    C_ = np.array(Cs); g = np.unique(np.round(Cn[0], 6)); W = (g[-1] - g[0] + 0.05) * LN10      # c grid edges (hier.Resid)
    return dict(M=np.array(Ms), lnc=C_, w=np.array(Ws), logZ=np.array(LZ), lo=np.full(C_.shape, (g[0] - 0.025) * LN10), W=np.full(len(C_), W))
