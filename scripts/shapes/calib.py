"""Image-simulation calibration of the KSB+ pipeline: multiplicative bias m(S/N, size), additive bias c, PSF leakage alpha.

Design (per field = fixed galaxy/star/noise realisation): 8 renderings = {rot 0, 90 deg of intrinsic orientations} x
{+g1,-g1,+g2,-g2} (|g| = g0).  Objects detected+usable in all 8 are matched by position, so
    m_1 = < [g1(+g1)-g1(-g1)]_rot0 + [..]_rot90 > / (4 g0) - 1     (and likewise m_2 with g2)
is free of shape noise to first order (shape noise cancels between the rotated pair, noise cancels between +/-).
"""
import json, time, sys
from dataclasses import asdict
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from joblib import Parallel, delayed
from . import sims, pipeline as pl

VARIANTS = [(rot, g) for rot in (0, 1) for g in ((1, 0), (-1, 0), (0, 1), (0, -1))]
SNR_EDGES = np.array([10, 14, 20, 30, 50, 100, 1e5])
SIZE_EDGES = np.array([1.15, 1.4, 1.8, 2.5, 4.0, 1e3])


def _one_variant(cfg, seed, rot, g, g0, pp, with_truth=False):
    f = sims.make_field(cfg, seed)
    im = sims.render(f, g=(g[0] * g0, g[1] * g0), rot90=bool(rot))
    r = pl.run_array(im, pp, log=lambda *a: None)
    c = r['cat']
    keys = ('x', 'y', 'g1', 'g2', 'e1o', 'e2o', 'snr', 'sig_g', 'rh', 'mag', 'flags', 'pstar1', 'pstar2', 'Pg')
    out = {k: np.asarray(c[k]) for k in keys}
    out['rh_star'] = r['meta']['rh_star_px']
    out['psf_val'] = r['meta']['psf_val']
    return out


def run_field(cfg, seed, g0, pp, variants=VARIANTS, nj=1):
    res = Parallel(n_jobs=nj)(delayed(_one_variant)(cfg, seed, rot, g, g0, pp) for rot, g in variants)
    return res


def match_field(res, tol=1.5, ign=0):   # ign: flag bits ignored when selecting usable objects (default 0 = flags==0)
    """Objects usable in all variants -> arrays shaped (nvar, nobj)."""
    ref = res[0]
    use0 = np.where((ref['flags'] & ~ign) == 0)[0]
    tree0 = cKDTree(np.stack([ref['x'], ref['y']], 1))
    idx = [use0]
    ok = np.ones(len(use0), bool)
    for r in res[1:]:
        d, j = cKDTree(np.stack([r['x'], r['y']], 1)).query(np.stack([ref['x'][use0], ref['y'][use0]], 1))
        ok &= (d < tol) & ((r['flags'][j] & ~ign) == 0)
        idx.append(j)
    out = {}
    for k in ('g1', 'g2', 'snr', 'sig_g', 'rh', 'mag', 'e1o', 'e2o', 'pstar1', 'pstar2'):
        out[k] = np.stack([r[k][ix] for r, ix in zip(res, idx)])[:, ok]
    out['rh_star'] = ref['rh_star']
    return out


def response(M, g0, w=None):
    """Per-object response m1, m2 estimates from matched arrays (nvar=8)."""
    v = M
    # variant order: rot0:(+1,-1,2+,2-), rot1: same
    d1 = (v['g1'][0] - v['g1'][1]) + (v['g1'][4] - v['g1'][5])
    d2 = (v['g2'][2] - v['g2'][3]) + (v['g2'][6] - v['g2'][7])
    return d1 / (4 * g0), d2 / (4 * g0)


def assemble(fields, g0, pp, ign=0):
    """Concatenate matched objects of all fields."""
    cols = {}
    for res in fields:
        M = match_field(res, ign=ign)
        r1, r2 = response(M, g0)
        n = len(r1)
        base = dict(r1=r1, r2=r2, snr=M['snr'].mean(0), rh=M['rh'].mean(0) if 'rh' in M else None,
                    size=(M['rh'].mean(0) / M['rh_star']), sig=M['sig_g'].mean(0),
                    c1=M['g1'].mean(0), c2=M['g2'].mean(0),
                    ps1=M['pstar1'].mean(0), ps2=M['pstar2'].mean(0), mag=M['mag'].mean(0))
        # raw additive PSF-uncorrected shapes (for alpha_raw)
        base['eo1'] = M['e1o'].mean(0); base['eo2'] = M['e2o'].mean(0)
        for k, v in base.items():
            cols.setdefault(k, []).append(v)
    out = {k: np.concatenate(v) for k, v in cols.items()}
    out['w'] = 1.0 / (pp.sig_int ** 2 + out['sig'] ** 2)
    return out


def _wmean_err(x, w, nboot=300, seed=1):
    rng = np.random.default_rng(seed)
    m = np.sum(w * x) / np.sum(w)
    n = len(x)
    if n < 5:
        return m, np.nan
    b = []
    for _ in range(nboot):
        i = rng.integers(0, n, n)
        b.append(np.sum(w[i] * x[i]) / np.sum(w[i]))
    return m, float(np.std(b))


def table(T, snr_edges=SNR_EDGES, size_edges=SIZE_EDGES):
    """m(S/N,size) table from assembled arrays (weighted, average of components 1,2)."""
    ns, nz = len(snr_edges) - 1, len(size_edges) - 1
    m = np.full((ns, nz), np.nan); me = np.full((ns, nz), np.nan); cnt = np.zeros((ns, nz), int)
    for i in range(ns):
        for j in range(nz):
            s = (T['snr'] >= snr_edges[i]) & (T['snr'] < snr_edges[i + 1]) & (T['size'] >= size_edges[j]) & (T['size'] < size_edges[j + 1])
            cnt[i, j] = s.sum()
            if s.sum() >= 30:
                x = np.concatenate([T['r1'][s], T['r2'][s]]) - 1
                w = np.concatenate([T['w'][s], T['w'][s]])
                m[i, j], me[i, j] = _wmean_err(x, w)
    return dict(snr_edges=snr_edges.tolist(), size_edges=size_edges.tolist(), m=m.tolist(), m_err=me.tolist(), n=cnt.tolist())


def lookup(tab, snr, size):
    """Nearest-bin m for arrays (empty bins -> nearest populated bin in index space)."""
    se, ze = np.array(tab['snr_edges']), np.array(tab['size_edges'])
    m = np.array(tab['m'], float)
    if np.isnan(m).any():
        ii, jj = np.where(~np.isnan(m))
        for a in range(m.shape[0]):
            for b in range(m.shape[1]):
                if np.isnan(m[a, b]):
                    k = np.argmin((ii - a) ** 2 + (jj - b) ** 2); m[a, b] = m[ii[k], jj[k]]
    i = np.clip(np.searchsorted(se, snr, side='right') - 1, 0, m.shape[0] - 1)
    j = np.clip(np.searchsorted(ze, size, side='right') - 1, 0, m.shape[1] - 1)
    return m[i, j]


def summarize(T, tab=None):
    """Global weighted m, c, alpha (with bootstrap errors); if `tab` given, after applying the table."""
    mm = lookup(tab, T['snr'], T['size']) if tab is not None else np.zeros(len(T['snr']))
    r1 = T['r1'] / (1 + mm) - 1
    r2 = T['r2'] / (1 + mm) - 1
    w = T['w']
    out = {}
    out['m1'] = _wmean_err(r1, w); out['m2'] = _wmean_err(r2, w)
    out['m'] = _wmean_err(np.concatenate([r1, r2]), np.concatenate([w, w]))
    out['c1'] = _wmean_err(T['c1'] / (1 + mm), w); out['c2'] = _wmean_err(T['c2'] / (1 + mm), w)
    # per-S/N-bin m
    bins = []
    for i in range(len(SNR_EDGES) - 1):
        s = (T['snr'] >= SNR_EDGES[i]) & (T['snr'] < SNR_EDGES[i + 1])
        if s.sum() > 30:
            mu, er = _wmean_err(np.concatenate([r1[s], r2[s]]), np.concatenate([w[s], w[s]]))
            bins.append((float(SNR_EDGES[i]), float(SNR_EDGES[i + 1]), int(s.sum()), mu, er))
    out['m_by_snr'] = bins
    bins = []
    for j in range(len(SIZE_EDGES) - 1):
        s = (T['size'] >= SIZE_EDGES[j]) & (T['size'] < SIZE_EDGES[j + 1])
        if s.sum() > 30:
            mu, er = _wmean_err(np.concatenate([r1[s], r2[s]]), np.concatenate([w[s], w[s]]))
            bins.append((float(SIZE_EDGES[j]), float(SIZE_EDGES[j + 1]), int(s.sum()), mu, er))
    out['m_by_size'] = bins
    out['n_obj'] = int(len(w))
    return out


def leakage(T, tab=None):
    """alpha: slope of the (calibrated) g_i (mean over the 8 variants -> m*g cancels) against the PSF smear polarisation
    p*_i (model), and of the *uncorrected* e_i (alpha_raw)."""
    mm = lookup(tab, T['snr'], T['size']) if tab is not None else 0
    w = T['w']
    out = {}
    rng = np.random.default_rng(3)
    for name, y1, y2 in (('alpha', T['c1'] / (1 + mm), T['c2'] / (1 + mm)), ('alpha_raw', T['eo1'], T['eo2'])):
        x = np.concatenate([T['ps1'], T['ps2']]); y = np.concatenate([y1, y2]); ww = np.concatenate([w, w])
        def fit(ix):
            X, Y, W = x[ix], y[ix], ww[ix]
            xm, ym = np.average(X, weights=W), np.average(Y, weights=W)
            return np.sum(W * (X - xm) * (Y - ym)) / np.sum(W * (X - xm) ** 2)
        a = fit(np.arange(len(x)))
        bs = [fit(rng.integers(0, len(x), len(x))) for _ in range(200)]
        out[name] = (float(a), float(np.std(bs)))
    return out


def run_set(cfg, seeds, g0, pp, cache=None, nj=8, log=print):
    fields = []
    for s in seeds:
        fn = None if cache is None else Path(cache) / f'field_{s}_g{g0}.npz'
        if fn is not None and fn.exists():
            z = np.load(fn, allow_pickle=True); fields.append(list(z['res'])); continue
        t = time.time()
        res = run_field(cfg, s, g0, pp, nj=nj)
        log(f'  field {s} g0={g0}: {time.time()-t:.0f}s, nusable/img={[int((r["flags"]==0).sum()) for r in res][:3]}')
        if fn is not None:
            fn.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(fn, res=np.array(res, dtype=object))
        fields.append(res)
    return fields
