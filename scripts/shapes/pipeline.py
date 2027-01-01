"""Detection, star selection, PSF model and KSB+ shape measurement on a (tile of an) image array.
Instrument-agnostic: everything is in pixels; the caller supplies zero point, pixel scale and the pixel->sky Jacobian."""
from dataclasses import dataclass, field
import numpy as np
from scipy import ndimage as ndi
from scipy.ndimage import gaussian_filter
from . import ksb

# flag bits
EDGE, BADWHT, BLEND, LOWSNR, SMALL, MEASFAIL, STAR, LARGE, SHIFT, EXTREME, NOPSF = 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024
FLAGNAMES = dict(EDGE=EDGE, BADWHT=BADWHT, BLEND=BLEND, LOWSNR=LOWSNR, SMALL=SMALL, MEASFAIL=MEASFAIL, STAR=STAR,
                 LARGE=LARGE, SHIFT=SHIFT, EXTREME=EXTREME, NOPSF=NOPSF)


@dataclass
class Params:
    zp: float = 27.0
    pixscale: float = 0.2
    det_fwhm: float = 3.5          # px, detection kernel FWHM (refined by caller if known)
    det_nsigma: float = 3.0        # on the smoothed image
    det_npix: int = 8
    deblend_nlevels: int = 32
    deblend_contrast: float = 0.005
    bkg_box: int = 64
    star_snr: float = 80.0
    star_rh_clip: float = 3.0
    rg_ratio: tuple = (0.9, 5.0)   # r_g grid span in units of the star half-light radius
    n_rg: int = 10
    psf_order: int = 3
    psf_clip: float = 3.5
    snr_min: float = 10.0          # windowed S/N cut (flag LOWSNR)
    size_min: float = 1.15         # r_h / r_h(star) below this -> SMALL
    size_max: float = 8.0          # r_h / r_h(star) above this -> LARGE
    blend_frac: float = 0.15       # weighted fraction of window masked by neighbours -> BLEND
    bad_frac: float = 0.05
    sig_int: float = 0.26          # intrinsic per-component g scatter used in weights (refined from data)
    max_shift: float = 2.5         # px, centroid shift from detection position -> SHIFT
    stamp_max: int = 44


# ------------------------------------------------------------------ background / detection
def background(img, bad, box, mask_src=None):
    from photutils.background import Background2D, MedianBackground, StdBackgroundRMS
    m = bad if mask_src is None else (bad | mask_src)
    b = Background2D(img, box, filter_size=(3, 3), mask=m, bkg_estimator=MedianBackground(),
                     bkg_rms_estimator=StdBackgroundRMS(), exclude_percentile=30.0)
    return b.background.astype(np.float32), b.background_rms.astype(np.float32)


def detect(img, bad, p):
    """Returns dict(sub=sky-subtracted image, rms, seg (int32 labels, deblended), cat (dict of arrays))."""
    from photutils.segmentation import (SourceCatalog, detect_sources, deblend_sources)
    work = np.where(bad, 0, img).astype(np.float32)
    sig = p.det_fwhm / 2.3548
    conv = gaussian_filter(work, sig, mode='nearest')
    bkg, rms = background(work, bad, p.bkg_box)
    cb, cr = background(conv, bad, p.bkg_box)
    seg0 = detect_sources(conv - cb, p.det_nsigma * cr, p.det_npix, mask=bad)
    if seg0 is not None:
        grow = ndi.binary_dilation(seg0.data > 0, iterations=4)
        bkg, rms = background(work, bad, p.bkg_box, grow)
        cb, cr = background(conv, bad, p.bkg_box, grow)
    sub = work - bkg
    csub = conv - cb
    seg = detect_sources(csub, p.det_nsigma * cr, p.det_npix, mask=bad)
    if seg is None:
        return dict(sub=sub, rms=rms, seg=np.zeros(img.shape, np.int32), cat=None, bkg=bkg)
    seg = deblend_sources(csub, seg, p.det_npix, n_levels=p.deblend_nlevels, contrast=p.deblend_contrast,
                          progress_bar=False)
    cat = SourceCatalog(sub, seg, convolved_data=csub, error=rms, mask=bad)
    rh = np.asarray(cat.flux_radius(0.5), float)
    kf = np.asarray(cat.kron_flux, float)
    ke = np.asarray(cat.kron_flux_err, float)
    c = dict(label=np.asarray(cat.label), x=np.asarray(cat.x_centroid, float), y=np.asarray(cat.y_centroid, float),
             flux=kf, snr_kron=kf / np.where(ke > 0, ke, np.nan), rh=rh, area=np.asarray(cat.area, float),
             peak=np.asarray(cat.max_value, float))
    return dict(sub=sub, rms=rms, seg=seg.data.astype(np.int32), cat=c, bkg=bkg)


def noise_kappa(sub, seg, bad, rms, rgs=(1.5, 3.0, 6.0)):
    """Empirical/white-noise ratio of the Gaussian-window flux scatter on empty sky (noise correlation in coadds)."""
    sky = ~ndi.binary_dilation((seg > 0) | bad, iterations=int(3 * max(rgs)))
    out = []
    s0 = np.median(rms[sky]) if sky.any() else np.median(rms)
    for rg in rgs:
        f = gaussian_filter(np.where(seg > 0, 0, sub), rg, mode='nearest') * 2 * np.pi * rg ** 2
        v = f[sky]
        if v.size < 500:
            out.append(1.0); continue
        mad = 1.4826 * np.median(np.abs(v - np.median(v)))
        out.append(mad / (s0 * np.sqrt(np.pi) * rg))
    return np.array(rgs), np.array(out)


# ------------------------------------------------------------------ stars
def select_stars(c, p, pre_flag=None):
    """Size-magnitude locus.  Returns bool array over catalogue rows and the locus (rh_mode, rh_sigma)."""
    ok = np.isfinite(c['rh']) & np.isfinite(c['snr_kron']) & (c['snr_kron'] > p.star_snr) & (c['rh'] > 0.5)
    if pre_flag is not None:
        ok &= pre_flag
    if ok.sum() < 8:
        return np.zeros(len(c['x']), bool), (np.nan, np.nan)
    rh = c['rh'][ok]
    h, ed = np.histogram(rh, bins=np.arange(0.5, min(12, np.percentile(rh, 90) + 2), 0.05))
    k = np.argmax(h)
    mode = 0.5 * (ed[k] + ed[k + 1])
    sel = ok & (np.abs(c['rh'] - mode) < 0.25 * mode)
    for _ in range(6):
        v = c['rh'][sel]
        mode = np.median(v)
        sg = max(1.4826 * np.median(np.abs(v - mode)), 0.02 * mode)
        sel = ok & (np.abs(c['rh'] - mode) < p.star_rh_clip * sg)
    return sel, (mode, sg)


def rg_grid(rh_star, p):
    return rh_star * np.geomspace(p.rg_ratio[0], p.rg_ratio[1], p.n_rg)


def _stamp(sub, seg, bad, x, y, half, label):
    ny, nx = sub.shape
    ix, iy = int(round(x)), int(round(y))
    x0, x1, y0, y1 = ix - half, ix + half + 1, iy - half, iy + half + 1
    clipped = x0 < 0 or y0 < 0 or x1 > nx or y1 > ny
    X0, X1, Y0, Y1 = max(x0, 0), min(x1, nx), max(y0, 0), min(y1, ny)
    st = sub[Y0:Y1, X0:X1]
    sg = seg[Y0:Y1, X0:X1]
    bd = bad[Y0:Y1, X0:X1]
    other = (sg > 0) & (sg != label)
    return st, other, bd, X0, Y0, clipped


def measure_object(sub, seg, bad, rms, x, y, label, rg, p, rg_extra=None):
    half = int(min(np.ceil(4.5 * rg) + 2, p.stamp_max))
    st, other, bd, X0, Y0, clipped = _stamp(sub, seg, bad, x, y, half, label)
    use = ~(other | bd)
    sg = float(rms[int(round(y)), int(round(x))]) if 0 <= int(round(y)) < rms.shape[0] and 0 <= int(round(x)) < rms.shape[1] else float(np.median(rms))
    r = ksb.measure_stamp(st, use, x - X0, y - Y0, rg, sigma_pix=sg)
    if r is None:
        return None, clipped
    # weighted contamination fractions
    yy, xx = np.mgrid[0:st.shape[0], 0:st.shape[1]]
    W = np.exp(-((xx - r['cx']) ** 2 + (yy - r['cy']) ** 2) / (2 * rg ** 2))
    sw = W.sum()
    r['f_other'] = (W * other).sum() / sw
    r['f_bad'] = (W * bd).sum() / sw
    r['cx'] += X0
    r['cy'] += Y0
    return r, clipped


def measure_stars(state, sel, rgs, p):
    """KSB moments of selected stars on the r_g grid.  Returns dict of arrays (N, R, ...)."""
    c = state['cat']
    idx = np.where(sel)[0]
    keep, E, Psm, Psh, T, X, Y = [], [], [], [], [], [], []
    for i in idx:
        rr = []
        for rg in rgs:
            r, cl = measure_object(state['sub'], state['seg'], state['bad'], state['rms'], c['x'][i], c['y'][i],
                                   c['label'][i], rg, p)
            if r is None or cl or r['f_other'] > 0.2 or r['f_bad'] > 0.05:
                rr = None; break
            rr.append(r)
        if rr is None:
            continue
        keep.append(i)
        E.append([r['e'] for r in rr]); Psm.append([r['Psm'] for r in rr]); Psh.append([r['Psh'] for r in rr])
        T.append([r['T'] for r in rr]); X.append(rr[0]['cx']); Y.append(rr[0]['cy'])
    keep = np.array(keep, int)
    return dict(x=np.array(X), y=np.array(Y), e=np.array(E), Psm=np.array(Psm), Psh=np.array(Psh), T=np.array(T),
                snr=c['snr_kron'][keep], mag=-2.5 * np.log10(c['flux'][keep]) + p.zp, rgs=np.asarray(rgs))


# ------------------------------------------------------------------ PSF model
def _basis(x, y, order, size):
    u, v = 2 * np.asarray(x) / size[0] - 1, 2 * np.asarray(y) / size[1] - 1
    return np.stack([u ** i * v ** j for i in range(order + 1) for j in range(order + 1 - i)], -1)


class PSFModel:
    """Polynomial (x,y) model of the KSB star quantities p* = (P*sm)^-1 e*, q* = tr[(P*sm)^-1 P*sh]/2 at each r_g of the
    grid.  `size` = (nx, ny) of the full image for coordinate normalisation."""

    def __init__(self, order, size, clip=3.5):
        self.order, self.size, self.clip = order, size, clip

    def fit(self, S, seed=0):
        self.rgs = S['rgs']
        n, R = S['e'].shape[:2]
        pv = np.linalg.solve(S['Psm'], S['e'][..., None])[..., 0]            # (n,R,2)
        Q = np.linalg.solve(S['Psm'], S['Psh'])                              # (n,R,2,2)
        qv = 0.5 * (Q[..., 0, 0] + Q[..., 1, 1])                             # (n,R)
        Y = np.concatenate([pv, qv[..., None]], -1)                          # (n,R,3)
        B = _basis(S['x'], S['y'], self.order, self.size)
        good = np.ones(n, bool)
        ref = R // 2
        for _ in range(8):
            if good.sum() < 3 * B.shape[1]:
                break
            c = np.linalg.lstsq(B[good], Y[good][:, ref, :], rcond=None)[0]
            res = Y[:, ref, :] - B @ c
            sc = 1.4826 * np.median(np.abs(res[good]), axis=0) + 1e-9
            newgood = np.all(np.abs(res) < self.clip * sc, axis=1)
            if (newgood == good).all():
                break
            good = newgood
        self.good = good
        self.coef = np.stack([np.linalg.lstsq(B[good], Y[good][:, k, :], rcond=None)[0] for k in range(R)])  # (R,nb,3)
        self.S = S
        return self

    def predict(self, x, y, rg):
        """p (N,2), q (N,) at positions and per-object r_g (interpolated in log r_g)."""
        B = _basis(x, y, self.order, self.size)
        P = np.einsum('nb,rbc->nrc', B, self.coef)   # (N,R,3)
        lr = np.log(self.rgs)
        t = np.clip(np.log(np.asarray(rg)), lr[0], lr[-1])
        k = np.clip(np.searchsorted(lr, t) - 1, 0, len(lr) - 2)
        f = (t - lr[k]) / (lr[k + 1] - lr[k])
        ar = np.arange(len(t))
        out = P[ar, k] * (1 - f)[:, None] + P[ar, k + 1] * f[:, None]
        return out[:, :2], out[:, 2]

    # ---- validation: k-fold leave-out residuals of star e* (observed star shape) and size
    def validate(self, nfold=5, seed=0):
        S = self.S
        idx = np.where(self.good)[0]
        rng = np.random.default_rng(seed)
        perm = rng.permutation(idx)
        ref = len(self.rgs) // 2
        B = _basis(S['x'], S['y'], self.order, self.size)
        e = S['e'][:, ref, :]
        T = S['T'][:, ref]
        res_e = np.zeros((len(S['x']), 2)); res_T = np.zeros(len(S['x']))
        for f in range(nfold):
            te = perm[f::nfold]
            tr = np.setdiff1d(idx, te)
            for arr, out in ((e, res_e), (T, res_T)):
                y = arr[tr]
                c = np.linalg.lstsq(B[tr], y, rcond=None)[0]
                out[te] = arr[te] - B[te] @ c
        sel = idx
        d = dict(n_star=int(len(S['x'])), n_used=int(len(idx)), ref_rg=float(self.rgs[ref]),
                 e_mean=S['e'][sel, ref].mean(0).tolist(), e_rms=S['e'][sel, ref].std(0).tolist(),
                 res_e1_rms=float(res_e[sel, 0].std()), res_e2_rms=float(res_e[sel, 1].std()),
                 res_e1_mean=float(res_e[sel, 0].mean()), res_e2_mean=float(res_e[sel, 1].mean()),
                 res_T_frac_rms=float((res_T[sel] / T[sel]).std()))
        # rho-1 (cheap): <de de> of residuals in separation bins (pixels)
        from scipy.spatial import cKDTree
        xy = np.stack([S['x'][sel], S['y'][sel]], 1)
        tree = cKDTree(xy)
        edges = np.geomspace(20, 0.3 * max(self.size), 8)
        pairs = tree.query_pairs(edges[-1], output_type='ndarray')
        dd = np.hypot(*(xy[pairs[:, 0]] - xy[pairs[:, 1]]).T) if len(pairs) else np.array([])
        r1 = []
        for a, b in zip(edges[:-1], edges[1:]):
            m = (dd >= a) & (dd < b)
            if m.sum() < 20:
                r1.append(np.nan); continue
            i, j = pairs[m, 0], pairs[m, 1]
            ee = res_e[sel]
            r1.append(float(np.mean(ee[i, 0] * ee[j, 0] + ee[i, 1] * ee[j, 1])))
        d['rho1_edges_px'] = edges.tolist(); d['rho1'] = r1
        return d


# ------------------------------------------------------------------ galaxies
def measure_galaxies(state, psf, p, O, kap, pixscale):
    """Measure every non-star detection.  Returns dict of arrays (pixel coords x,y are tile-array coordinates)."""
    c = state['cat']
    sub, seg, bad, rms = state['sub'], state['seg'], state['bad'], state['rms']
    n = len(c['x'])
    rh_star = psf.rh_star
    ks_rg, ks_k = kap
    out = {k: np.full(n, np.nan) for k in ('e1o', 'e2o', 'g1', 'g2', 'snr', 'sig_g', 'rg', 'f_other', 'f_bad', 'Pg', 'shift',
                                           'g1pix', 'g2pix')}
    flags = np.zeros(n, np.int32)
    flags[state['starflag']] |= STAR
    ratio = c['rh'] / rh_star
    bads = ~np.isfinite(c['rh']) | ~np.isfinite(ratio)
    flags[bads] |= MEASFAIL
    flags[ratio < p.size_min] |= SMALL
    flags[ratio > p.size_max] |= LARGE
    todo = np.where((flags & (STAR | MEASFAIL | LARGE)) == 0)[0]
    rg_lo, rg_hi = psf.rgs[0], psf.rgs[-1]
    rgs = np.clip(c['rh'][todo], rg_lo, rg_hi)
    pp, qq = psf.predict(c['x'][todo], c['y'][todo], rgs)
    for t, i in enumerate(todo):
        rg = rgs[t]
        r, cl = measure_object(sub, seg, bad, rms, c['x'][i], c['y'][i], c['label'][i], rg, p)
        if r is None:
            flags[i] |= MEASFAIL; continue
        if cl:
            flags[i] |= EDGE
        kappa = np.exp(np.interp(np.log(rg), np.log(ks_rg), np.log(ks_k)))
        snr = r['snr'] / kappa
        Psm = r['Psm']
        ecorr = r['e'] - Psm @ pp[t]
        Pg = 0.5 * np.trace(r['Psh'] - qq[t] * Psm)
        if Pg <= 0.05:
            flags[i] |= MEASFAIL; continue
        g = ecorr / Pg
        sg = np.sqrt(0.5 * np.sum(r['sig_e'] ** 2)) * kappa / Pg
        out['g1pix'][i], out['g2pix'][i] = g
        out['g1'][i], out['g2'][i] = ksb.to_sky(g[0], g[1], O)
        out['e1o'][i], out['e2o'][i] = ksb.to_sky(r['e'][0], r['e'][1], O)
        out['snr'][i], out['sig_g'][i], out['rg'][i], out['Pg'][i] = snr, sg, rg, Pg
        out['f_other'][i], out['f_bad'][i] = r['f_other'], r['f_bad']
        out['shift'][i] = np.hypot(r['cx'] - c['x'][i], r['cy'] - c['y'][i])
        out['x_ksb'] = out.get('x_ksb', np.full(n, np.nan)); out['y_ksb'] = out.get('y_ksb', np.full(n, np.nan))
        out['x_ksb'][i], out['y_ksb'][i] = r['cx'], r['cy']
        if r['f_other'] > p.blend_frac: flags[i] |= BLEND
        if r['f_bad'] > p.bad_frac: flags[i] |= BADWHT
        if snr < p.snr_min: flags[i] |= LOWSNR
        if out['shift'][i] > p.max_shift: flags[i] |= SHIFT
        if np.hypot(*g) > 1.5: flags[i] |= EXTREME
    out['flags'] = flags
    return out


@dataclass
class TileResult:
    cat: dict
    stars: dict
    meta: dict = field(default_factory=dict)


def prepare_state(img, bad, p):
    st = detect(img, bad, p)
    st['bad'] = bad
    return st


def run_array(img, p, bad=None, O=np.eye(2), log=print):
    """Whole pipeline on one array (single tile): used for simulations and as the reference implementation."""
    import time
    t0 = time.time()
    bad = np.zeros(img.shape, bool) if bad is None else bad
    st = prepare_state(img, bad, p)
    c = st['cat']
    if c is None:
        return None
    log(f'  detected {len(c["x"])} objects ({time.time()-t0:.0f}s)')
    sel, (mode, sg) = select_stars(c, p)
    st['starflag'] = sel
    rgs = rg_grid(mode, p)
    S = measure_stars(st, sel, rgs, p)
    if len(S['x']) < 3 * (p.psf_order + 1) * (p.psf_order + 2) // 2:
        raise RuntimeError(f'too few stars ({len(S["x"])}) for PSF order {p.psf_order}')
    psf = PSFModel(p.psf_order, (img.shape[1], img.shape[0]), p.psf_clip).fit(S)
    psf.rh_star = mode
    val = psf.validate()
    kap = noise_kappa(st['sub'], st['seg'], bad, st['rms'])
    log(f'  stars {len(S["x"])} (used {int(psf.good.sum())}), rh*={mode:.2f}px, kappa={np.round(kap[1],2)} ({time.time()-t0:.0f}s)')
    g = measure_galaxies(st, psf, p, O, kap, p.pixscale)
    cat = dict(x=c['x'], y=c['y'], label=c['label'], flux=c['flux'], rh=c['rh'], peak=c['peak'],
               mag=-2.5 * np.log10(np.where(c['flux'] > 0, c['flux'], np.nan)) + p.zp, **g)
    # star ellipticity at the position (model, for leakage tests): p* at reference rg
    pm, _ = psf.predict(c['x'], c['y'], np.full(len(c['x']), psf.rgs[len(psf.rgs) // 2]))
    cat['pstar1'], cat['pstar2'] = pm[:, 0], pm[:, 1]
    meta = dict(rh_star_px=float(mode), rh_star_sig=float(sg), n_star=int(len(S['x'])), psf_val=val,
                kappa_rg=kap[0].tolist(), kappa=kap[1].tolist(), seconds=time.time() - t0)
    log(f'  done ({time.time()-t0:.0f}s)')
    return dict(cat=cat, meta=meta, psf=psf, stars=S)
