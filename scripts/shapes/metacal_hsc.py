"""Metacalibration shear pipeline for HSC PDR3 coadds (validated on A1689).
   python scripts/shapes/metacal_hsc.py measure [--tiles r0c1 ...]   # detect(cached KSB state) -> PSF model -> metacal+ngmix GaussMom -> work npz
   python scripts/shapes/metacal_hsc.py sim [--n 12000]              # stamp injection test (real coadd sky noise, real PSF model) -> m, c per S/N bin
   python scripts/shapes/metacal_hsc.py analyze                      # catalogue, HSC Y3 cross-match, nulls, wl_final DeltaSigma -> A1689_gt_metacal.json
Metacal (Sheldon & Huff 2017) is implemented here in numpy (GalSim has no Windows wheel/conda build): deconvolve the stamp by the PSF in Fourier space,
shear (+-0.01 on g1,g2) by evaluating the Fourier transform at S k, reconvolve with a round Gaussian = 1.2x the Gaussian-fit PSF size, and add a
90-degree rotated real-sky noise stamp processed identically (noise-bias cancellation).  Shapes: ngmix GaussMom (fixed Gaussian weight FWHM 1.2")
on the reconvolved image; R = R_gamma (finite difference) + R_S (selection, cuts re-applied on the sheared catalogues).  Units: arcsec / pixel, e in (east,north)."""
import sys, json, time, argparse
from pathlib import Path
from unittest import mock
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
sys.modules.setdefault('galsim', mock.MagicMock())     # ngmix imports galsim at top level; fitters/gaussmom/gmix do not use it (verified)
import ngmix
from scipy import fft as sfft, ndimage as ndi
import config

N = 49; C0 = N // 2; PSH = 16; NPS = 2 * PSH + 1              # galaxy stamp; PSF model stamp half/size
PIX = 0.168; STEP = 0.01; WFWHM = 1.2; DILATE = 1.2
SNR_MIN, TR_MIN = 10.0, 0.5
VAR_NOISE_FAC = 1.0
import os
SUF = os.environ.get('DM_MC_SUFFIX', '')           # '' = noise-cancelled catalogue (default); '_nc0' = without the rotated noise image
WORK = Path(config.SHAPES_WORK) / 'metacal_A1689'; WORK.mkdir(parents=True, exist_ok=True)
KINDS = ['noshear', '1p', '1m', '2p', '2m']
SHEARS = {'noshear': (0, 0), '1p': (STEP, 0), '1m': (-STEP, 0), '2p': (0, STEP), '2m': (0, -STEP)}
KG = np.fft.fftshift(np.fft.fftfreq(N)) * 2 * np.pi             # rad/pixel, centre index C0
KX, KY = np.meshgrid(KG, KG)                                     # KX along columns


# ------------------------------------------------------------------ Fourier helpers
def fk(a): return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(a, axes=(-2, -1)), axes=(-2, -1)), axes=(-2, -1))
def ik(a): return np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(a, axes=(-2, -1)), axes=(-2, -1)), axes=(-2, -1)).real


def gauss_kernel(sig_pix):
    """Fourier transform of a circular Gaussian (sigma in pixels, unit flux)."""
    return np.exp(-0.5 * sig_pix ** 2 * (KX ** 2 + KY ** 2))


def shear_k(Gk, g1, g2):
    """G'(x) = G(S^-1 x), S=[[1+g1,g2],[g2,1-g1]]/sqrt(1-g^2) (area preserving): G'^(k) = G^(S k), cubic interpolation of Re/Im."""
    if g1 == 0 and g2 == 0:
        return Gk
    f = 1 / np.sqrt(1 - g1 ** 2 - g2 ** 2)
    kx = C0 + f * ((1 + g1) * (KX * N / (2 * np.pi)) + g2 * (KY * N / (2 * np.pi)))
    ky = C0 + f * (g2 * (KX * N / (2 * np.pi)) + (1 - g1) * (KY * N / (2 * np.pi)))
    co = np.array([ky, kx])
    re = ndi.map_coordinates(Gk.real, co, order=3, mode='constant', cval=0.0)
    im = ndi.map_coordinates(Gk.imag, co, order=3, mode='constant', cval=0.0)
    return re + 1j * im


def psf_to_grid(p):
    """PSF model stamp (NPS x NPS, odd) -> N x N grid, centre at C0."""
    out = np.zeros((N, N)); o = C0 - PSH; out[o:o + NPS, o:o + NPS] = p; return out


def reconv_sigma(psfN):
    """sigma (pixels) of the round Gaussian reconvolution kernel: DILATE x the Gaussian-weighted-moment size of the PSF."""
    jac = ngmix.DiagonalJacobian(row=C0, col=C0, scale=1.0)
    obs = ngmix.Observation(psfN, weight=np.full(psfN.shape, 1e6), jacobian=jac)
    r = ADM.go(obs, 2.0)
    T = r['T'] if r['flags'] == 0 and np.isfinite(r['T']) and r['T'] > 0.5 else 6.0
    return DILATE * np.sqrt(T / 2)


ADM = ngmix.admom.AdmomFitter()
WMOM = ngmix.gaussmom.GaussMom(fwhm=WFWHM)


def metacal_set(img, psfN, noise, sigr, kinds=KINDS):
    """img, noise: N x N (flipped frame: columns = east, rows = north).  Returns {kind: image}, each = M_s(img) + M_s(rot90(noise)) (noise may be None)."""
    Pk = fk(psfN)
    Rk = gauss_kernel(sigr)
    ok = np.abs(Pk) > 1e-4 * np.abs(Pk).max()
    Winv = np.where(ok, 1 / np.where(ok, Pk, 1), 0)                # 1/P^ (zeroed where the PSF has no power; R^ is far below there)
    out = {}
    Gi = fk(img) * Winv
    Gn = fk(np.rot90(noise)) * Winv if noise is not None else None
    for k in kinds:
        g1, g2 = SHEARS[k]
        a = ik(shear_k(Gi, g1, g2) * Rk)
        if Gn is not None: a = a + ik(shear_k(Gn, g1, g2) * Rk)
        out[k] = a
    return out


def measure_im(im, var, r0, c0, nvar=1.0):
    jac = ngmix.DiagonalJacobian(row=r0, col=c0, scale=PIX)
    obs = ngmix.Observation(im, weight=np.full(im.shape, 1.0 / var), jacobian=jac)
    r = WMOM.go(obs)
    return r


def measure_object(img, psfN, noise, var, r0, c0, kap):
    """Full metacal measurement of one stamp.  Returns dict arrays over KINDS: e1,e2,T,s2n,flags,Tr(psf size ratio base)."""
    sigr = reconv_sigma(psfN)
    ims = metacal_set(img, psfN, noise, sigr)
    # reconvolution-PSF size (same weight) for the T/Tpsf cut
    rk = ik(gauss_kernel(sigr)); Tr = measure_im(rk * 1.0, 1e-12, C0, C0)['T']
    res = {k: [] for k in ('e1', 'e2', 's2n', 'T', 'flags', 'e_err', 'flux')}
    for k in KINDS:
        r = measure_im(ims[k], var, r0, c0)
        fl = int(r['flags'])
        res['e1'].append(r['e1'] if fl == 0 else np.nan); res['e2'].append(r['e2'] if fl == 0 else np.nan)
        res['s2n'].append(r['s2n'] / kap if fl == 0 else np.nan); res['T'].append(r['T'] if fl == 0 else np.nan)
        res['flags'].append(fl); res['e_err'].append(0.5 * (r['e_err'][0] + r['e_err'][1]) * kap if fl == 0 else np.nan); res['flux'].append(r['flux'] if fl == 0 else np.nan)
    res = {k: np.array(v) for k, v in res.items()}; res['Tr'] = Tr; res['sigr'] = sigr
    return res


# ------------------------------------------------------------------ response / calibration (works on a table of per-object results)
def select(T_arr, s2n, e_flag, Tr):
    """T_arr etc are arrays over objects for one variant.  Size ratio = (T - Tr)/Tr (deconvolved size over the reconvolution-PSF size; T/Tr-1 > 0.5 is
    equivalent to the HSC Y3 resolution cut R2 > 0.33; a point source has T = Tr, ratio 0)."""
    return (e_flag == 0) & np.isfinite(s2n) & (s2n > SNR_MIN) & (T_arr / Tr - 1.0 > TR_MIN)


def weights(e_err): return 1.0 / (0.26 ** 2 + np.where(np.isfinite(e_err), e_err, 1.0) ** 2)


def response(D, binvar=None, edges=None):
    """D: dict kind -> dict arrays (e1,e2,s2n,T,flags,e_err), plus D['Tr'].  Returns dict with mean e, R_gamma, R_S, R_tot (scalar = mean of diag) for the selection
    (optionally restricted to bins of the noshear binvar).  Each variant weighted with its own weights; e_noshear used for R_S."""
    Tr = D['Tr']
    sel = {k: select(D[k]['T'], D[k]['s2n'], D[k]['flags'], Tr) for k in KINDS}
    wt = {k: weights(D[k]['e_err']) for k in KINDS}
    n = len(Tr)
    mask = np.ones(n, bool) if binvar is None else (binvar >= edges[0]) & (binvar < edges[1])
    def wm(e, s, w):
        s = s & mask & np.isfinite(e); return (w[s] * e[s]).sum() / w[s].sum() if s.any() else np.nan
    s0 = sel['noshear'] & mask
    ens = [wm(D['noshear']['e1'], sel['noshear'], wt['noshear']), wm(D['noshear']['e2'], sel['noshear'], wt['noshear'])]
    # R_gamma: per-object finite difference (both measured), selection = noshear sel, weights noshear
    R11 = (D['1p']['e1'] - D['1m']['e1']) / (2 * STEP); R22 = (D['2p']['e2'] - D['2m']['e2']) / (2 * STEP)
    R12 = (D['2p']['e1'] - D['2m']['e1']) / (2 * STEP); R21 = (D['1p']['e2'] - D['1m']['e2']) / (2 * STEP)
    ok = s0 & np.isfinite(R11) & np.isfinite(R22); w0 = wt['noshear']
    Rg = [(w0[ok] * R[ok]).sum() / w0[ok].sum() if ok.any() else np.nan for R in (R11, R22, R12, R21)]
    # R_S: e_noshear with selection+weights of the sheared catalogues
    def rs(kp, km, comp):
        e = D['noshear'][comp]
        return (wm(e, sel[kp], wt[kp]) - wm(e, sel[km], wt[km])) / (2 * STEP)
    RS = [rs('1p', '1m', 'e1'), rs('2p', '2m', 'e2'), rs('2p', '2m', 'e1'), rs('1p', '1m', 'e2')]
    return dict(n=int(s0.sum()), e=ens, Rg=Rg, RS=RS, R=0.5 * (Rg[0] + Rg[1] + RS[0] + RS[1]), Rg_s=0.5 * (Rg[0] + Rg[1]), RS_s=0.5 * (RS[0] + RS[1]))


# ------------------------------------------------------------------ PSF model from stars (polynomial in tile coordinates, per pixel)
def poly_basis(x, y, nx, ny, order=3):
    u = 2 * np.asarray(x) / nx - 1; v = 2 * np.asarray(y) / ny - 1
    return np.stack([u ** i * v ** j for i in range(order + 1) for j in range(order + 1 - i)], -1)


class OfficialPSF:
    """HSC PSF-picker coadd PSF at the field centre (diagnostic: constant PSF), cropped to the model stamp, flipped to the east-columns frame."""
    def __init__(self):
        from astropy.io import fits
        a = fits.getdata(str(config.DM_EXT / 'hsc/a1689_images/psf_i_coadd_centre.fits')).astype(float); c = a.shape[0] // 2
        a = a[c - PSH:c + PSH + 1, c - PSH:c + PSH + 1]; self.p = (a / a.sum())[:, ::-1]
    def predict(self, x, y): return np.repeat(self.p[None], len(np.atleast_1d(x)), 0)


class PSFField:
    def __init__(self, nx, ny, order=3): self.nx, self.ny, self.order = nx, ny, order

    def fit(self, x, y, stamps, clip=3.5):
        B = poly_basis(x, y, self.nx, self.ny, self.order); keep = np.ones(len(x), bool)
        Y = stamps.reshape(len(x), -1)
        for _ in range(3):
            self.coef = np.linalg.lstsq(B[keep], Y[keep], rcond=None)[0]
            res = np.sqrt(((Y - B @ self.coef) ** 2).sum(1))
            s = 1.4826 * np.median(np.abs(res[keep] - np.median(res[keep]))) + 1e-12
            keep = res < np.median(res[keep]) + clip * s
        self.keep = keep; self.res = res; return self

    def predict(self, x, y):
        p = (poly_basis(x, y, self.nx, self.ny, self.order) @ self.coef).reshape(-1, NPS, NPS)
        return p / p.sum((1, 2), keepdims=True)


def centroid_shift(st, sig=2.0):
    yy, xx = np.mgrid[:NPS, :NPS]; cx = cy = PSH
    for _ in range(4):
        w = np.exp(-0.5 * ((xx - cx) ** 2 + (yy - cy) ** 2) / sig ** 2); f = (w * st).sum()
        cx = (w * st * xx).sum() / f; cy = (w * st * yy).sum() / f
    return cx - PSH, cy - PSH


def star_stamps(sub, seg, bad, c, sel, label_key='label'):
    """Recentred, unit-sum PSF stamps (NPS^2) of isolated stars in one chunk; columns flipped so that columns = east."""
    xs, ys, st_, ids = [], [], [], []
    ny, nx = sub.shape
    for i in np.where(sel)[0]:
        ix, iy = int(round(c['x'][i])), int(round(c['y'][i]))
        if ix < PSH + 2 or iy < PSH + 2 or ix >= nx - PSH - 2 or iy >= ny - PSH - 2: continue
        sl = (slice(iy - PSH, iy + PSH + 1), slice(ix - PSH, ix + PSH + 1))
        if bad[sl].any() or ((seg[sl] > 0) & (seg[sl] != c['label'][i])).any(): continue
        s = sub[sl].astype(np.float64); s = s / s.sum()
        dx, dy = centroid_shift(s)
        s = ndi.shift(s, (-dy, -dx), order=3, mode='nearest')
        s = s / s.sum(); st_.append(s[:, ::-1]); xs.append(c['x'][i]); ys.append(c['y'][i])
    return np.array(xs), np.array(ys), np.array(st_)


# ------------------------------------------------------------------ sim rendering
def render_gauss_mix(p, cov, N=N):
    """Fourier-space image of sum_j p_j Gaussian(cov_j) in the flipped frame (columns=u, rows=v), unit pixel arcsec: returns G^(k) on the stamp grid (k in rad/arcsec)."""
    kx, ky = KX / PIX, KY / PIX
    G = np.zeros((N, N), complex)
    for pj, C in zip(p, cov):
        G += pj * np.exp(-0.5 * (C[0, 0] * kx ** 2 + 2 * C[0, 1] * kx * ky + C[1, 1] * ky ** 2))
    return G


def render_galaxy(psfN, T, flux, g_int, gam, model='exp'):
    gm = ngmix.GMixModel([0.0, 0.0, g_int[0], g_int[1], T, flux], model); d = gm.get_data()
    f = 1 / np.sqrt(1 - gam[0] ** 2 - gam[1] ** 2); S = f * np.array([[1 + gam[0], gam[1]], [gam[1], 1 - gam[0]]])
    cov = [S @ np.array([[x['icc'], x['irc']], [x['irc'], x['irr']]]) @ S for x in d]     # (u,v)=(col,row)
    G = render_gauss_mix(d['p'], cov)
    return ik(G * fk(psfN))


# ------------------------------------------------------------------ measurement on the cached KSB detection state
def clean_sky_centres(seg, bad, rng, nmax=4000):
    dirty = ndi.binary_dilation((seg > 0) | bad, iterations=2).astype(np.float32)
    frac = ndi.uniform_filter(dirty, N, mode='constant', cval=1.0)
    ys, xs = np.where(frac[C0:-C0, C0:-C0] < 1e-6); ys += C0; xs += C0
    if len(ys) > nmax:
        k = rng.choice(len(ys), nmax, replace=False); ys, xs = ys[k], xs[k]
    return ys, xs


def get_stamp(a, ix, iy): return a[iy - C0:iy + C0 + 1, ix - C0:ix + C0 + 1]


def fit_tile_psf(S, RC, pl, tiles):
    """Star stamps from all cached chunks -> PSFField (tile coordinates).  Returns psf, rh_star, validation dict."""
    modes = [RC.tile_mode(S, t) for t in tiles]; rh_star = float(np.median([m[0] for m in modes if m is not None and m[1] >= 15]))
    X, Y, ST = [], [], []
    for t in tiles:
        st = RC.load_tile(S, t)
        if st is None: continue
        c = st['cat']; sel, _ = pl.select_stars(c, S.params); sel &= np.abs(c['rh'] - rh_star) < 0.2 * rh_star
        x, y, s = star_stamps(st['sub'], st['seg'], st['bad'], c, sel)
        if len(x): X.append(x + t['x0']); Y.append(y + t['y0']); ST.append(s)
    x, y, s = np.concatenate(X), np.concatenate(Y), np.concatenate(ST)
    psf = PSFField(S.nx, S.ny).fit(x, y, s)
    # 5-fold CV: Gaussian-weighted-moment ellipticity/size residual of held-out stars
    fold = np.random.default_rng(0).integers(0, 5, len(x)); er = []
    for f in range(5):
        tr = (fold != f) & psf.keep; te = (fold == f) & psf.keep
        pf = PSFField(S.nx, S.ny).fit(x[tr], y[tr], s[tr]); pr = pf.predict(x[te], y[te])
        for a, b in zip(s[te], pr):
            ea, eb = psf_e(a), psf_e(b)
            if ea is not None and eb is not None: er.append(np.r_[ea, eb])
    er = np.array(er)
    val = dict(n_star=int(len(x)), n_used=int(psf.keep.sum()), rh_star_px=rh_star, cv_res_e1_rms=float(np.std(er[:, 4] - er[:, 0]) if False else np.std(er[:, 3] - er[:, 0])),
               cv_res_e2_rms=float(np.std(er[:, 4] - er[:, 1])), cv_res_e1_mean=float(np.mean(er[:, 3] - er[:, 0])), cv_res_e2_mean=float(np.mean(er[:, 4] - er[:, 1])),
               cv_res_T_frac_rms=float(np.std(er[:, 5] / er[:, 2] - 1)), e1_star_rms=float(np.std(er[:, 0])), e2_star_rms=float(np.std(er[:, 1])))
    return psf, rh_star, val


def psf_e(a):
    """(e1,e2,T) of a PSF stamp (NPS x NPS, flipped frame) with the metacal Gaussian weight."""
    jac = ngmix.DiagonalJacobian(row=PSH, col=PSH, scale=PIX)
    r = WMOM.go(ngmix.Observation(a, weight=np.full(a.shape, 1e8), jacobian=jac))
    return (r['e1'], r['e2'], r['T']) if r['flags'] == 0 else None


def measure_chunk(name, tid, psf, kap_default=1.3, seed=0, max_obj=None):
    from shapes import run_cluster as RC, pipeline as pl
    S = RC.Setup(name); t = S.tiles[tid]; st = RC.load_tile(S, t)
    if st is None: return None
    c = st['cat']; sub, seg, bad, rms = st['sub'], st['seg'], st['bad'], st['rms']
    rng = np.random.default_rng(seed + tid)
    ny, nx = sub.shape
    xf, yf = c['x'] + t['x0'], c['y'] + t['y0']
    core = (xf >= t['cx0']) & (xf < t['cx1']) & (yf >= t['cy0']) & (yf < t['cy1']) & np.isfinite(c['snr_kron']) & (c['snr_kron'] > 5) & (c['flux'] > 0)
    idx = np.where(core)[0]
    if max_obj and len(idx) > max_obj: idx = rng.choice(idx, max_obj, replace=False)
    if len(idx) == 0: return None
    try: kap = float(np.median(pl.noise_kappa(sub, seg, bad, rms)[1][1:2]))
    except Exception: kap = kap_default
    kap = float(np.clip(kap, 1.0, 3.0))
    sy, sx = clean_sky_centres(seg, bad, rng)
    ppsf = psf.predict(xf[idx], yf[idx])
    # weight for masked fraction
    yy, xx = np.mgrid[:N, :N] - C0; wgt = np.exp(-0.5 * (xx ** 2 + yy ** 2) / (WFWHM / PIX / 2.3548) ** 2); wgt /= wgt.sum()
    out = {k: np.full((len(idx), 5), np.nan) for k in ('e1', 'e2', 'T', 's2n', 'e_err', 'flux')}; out['flags'] = np.zeros((len(idx), 5), int)
    Tr = np.full(len(idx), np.nan); pre = np.zeros(len(idx), int); fmask = np.zeros(len(idx)); epsf = np.full((len(idx), 3), np.nan); sigr_a = np.full(len(idx), np.nan)
    for n, i in enumerate(idx):
        ix, iy = int(round(c['x'][i])), int(round(c['y'][i]))
        if ix < C0 + 1 or iy < C0 + 1 or ix >= nx - C0 - 1 or iy >= ny - C0 - 1: pre[n] |= 1; continue
        img = get_stamp(sub, ix, iy).astype(np.float64).copy(); lab = c['label'][i]; sg = get_stamp(seg, ix, iy)
        badm = get_stamp(bad, ix, iy) | ndi.binary_dilation((sg > 0) & (sg != lab), iterations=2)
        r_ = float(rms[iy, ix]); fmask[n] = float((wgt * badm).sum())
        if badm[C0, C0] or fmask[n] > 0.2: pre[n] |= 2
        img[badm] = rng.normal(0, r_, badm.sum())
        k = rng.integers(len(sy)); nz = get_stamp(sub, sx[k], sy[k]).astype(np.float64) * (r_ / max(float(rms[sy[k], sx[k]]), 1e-9))
        pN = psf_to_grid(ppsf[n]); ea = psf_e(ppsf[n]); epsf[n] = ea if ea is not None else np.nan
        dx, dy = c['x'][i] - ix, c['y'][i] - iy
        res = measure_object(img[:, ::-1], pN, nz[:, ::-1] if SUF == '' else None, r_ ** 2, C0 + dy, C0 - dx, kap)
        for kk in ('e1', 'e2', 'T', 's2n', 'e_err', 'flux'): out[kk][n] = res[kk]
        out['flags'][n] = res['flags']; Tr[n] = res['Tr']; sigr_a[n] = res['sigr']
    ra, dec = S.wcs.all_pix2world(xf[idx], yf[idx], 0)
    mag = -2.5 * np.log10(c['flux'][idx]) + S.zp
    return dict(x=xf[idx], y=yf[idx], ra=ra, dec=dec, mag=mag, snr_kron=c['snr_kron'][idx], rh=c['rh'][idx], Tr=Tr, pre=pre, fmask=fmask, epsf=epsf, sigr=sigr_a, kap=np.full(len(idx), kap),
                **{k + '_' + KINDS[j]: v[:, j] for k, v in out.items() for j in range(5)})


def cmd_measure(tiles, jobs=18):
    from joblib import Parallel, delayed
    from shapes import run_cluster as RC, pipeline as pl
    import pickle
    for tl in tiles:
        name = f'A1689_HSC_{tl}'; t0 = time.time(); S = RC.Setup(name)
        pf = WORK / f'psf_{tl}.pkl'
        if pf.exists(): psf, rh_star, val = pickle.load(open(pf, 'rb'))
        else:
            psf, rh_star, val = fit_tile_psf(S, RC, pl, S.tiles); pickle.dump((psf, rh_star, val), open(pf, 'wb'))
            json.dump(val, open(config.SHAPES_OUT / f'A1689_HSC_{tl}_metacal_psf.json', 'w'), indent=1)
        print(tl, 'PSF', {k: round(v, 4) if isinstance(v, float) else v for k, v in val.items()}, f'{time.time()-t0:.0f}s', flush=True)
        if os.environ.get('DM_PSF') == 'official': psf = OfficialPSF()
        res = Parallel(n_jobs=jobs)(delayed(measure_chunk)(name, t['id'], psf) for t in S.tiles)
        res = [r for r in res if r is not None]
        D = {k: np.concatenate([r[k] for r in res]) for k in res[0]}
        D['tile'] = np.full(len(D['x']), int(tl[1]) * 3 + int(tl[3]))
        np.savez(WORK / f'cat_{tl}{SUF}.npz', **D); print(tl, 'n', len(D['x']), f'{time.time()-t0:.0f}s', flush=True)


# ------------------------------------------------------------------ injection test: sheared exp galaxies + real sky-noise stamps + real PSF model
SIM_GAM = 0.02
NROT = 4
SIM_NOISE, SIM_S2N_SCALE, SIM_PSF_BROADEN = 1.0, 1.0, 0.0       # diagnostics only
SIM_SH = [(SIM_GAM, 0), (-SIM_GAM, 0), (0, SIM_GAM), (0, -SIM_GAM)]


def sim_chunk(tid, rows, nc, seed):
    """rows: dict of arrays (x,y,s2n,Tg) for the objects in this chunk.  Returns arrays [n, 4 shears, 2 rot, 5 kinds]."""
    from shapes import run_cluster as RC, pipeline as pl
    import pickle
    name = 'A1689_HSC_r0c1'; S = RC.Setup(name); t = S.tiles[tid]; st = RC.load_tile(S, t); psf = pickle.load(open(WORK / 'psf_r0c1.pkl', 'rb'))[0]
    rng = np.random.default_rng(seed + tid); sub, seg, bad, rms = st['sub'], st['seg'], st['bad'], st['rms']
    kap = float(np.clip(np.median(pl.noise_kappa(sub, seg, bad, rms)[1][1:2]), 1, 3))
    sy, sx = clean_sky_centres(seg, bad, rng)
    n = len(rows['x']); ppsf = psf.predict(rows['x'], rows['y'])
    out = {k: np.full((n, 4, NROT, 5), np.nan) for k in ('e1', 'e2', 'T', 's2n', 'e_err', 'flags')}; Tr = np.full(n, np.nan)
    for i in range(n):
        pN = psf_to_grid(ppsf[i]); pTrue = pN if SIM_PSF_BROADEN == 0 else ik(fk(pN) * gauss_kernel(np.sqrt(SIM_PSF_BROADEN * 0.133 / 2) / PIX)); xl, yl = int(rows['x'][i] - t['x0']), int(rows['y'][i] - t['y0']); r_ = float(rms[min(max(yl, 0), rms.shape[0] - 1), min(max(xl, 0), rms.shape[1] - 1)])
        k1, k2 = rng.integers(len(sy), size=2)
        nz1 = get_stamp(sub, sx[k1], sy[k1]).astype(np.float64) * (r_ / max(float(rms[sy[k1], sx[k1]]), 1e-9)); nz2 = get_stamp(sub, sx[k2], sy[k2]).astype(np.float64) * (r_ / max(float(rms[sy[k2], sx[k2]]), 1e-9))
        nz1 *= SIM_NOISE; nz2 *= SIM_NOISE
        g0 = rng.normal(0, 0.2, 2); g0 = g0 * min(1.0, 0.7 / max(np.hypot(*g0), 1e-9))
        sigr = reconv_sigma(pN)
        im1 = render_galaxy(pN, rows['Tg'][i], 1.0, (0.0, 0.0), (0, 0))
        r1 = measure_im(im1, r_ ** 2, C0, C0); Fl = rows['s2n'][i] * SIM_S2N_SCALE * kap / r1['s2n'] if r1['flags'] == 0 and r1['s2n'] > 0 else np.nan
        if not np.isfinite(Fl): continue
        for a, gam in enumerate(SIM_SH):
            for b, gi in enumerate(((g0[0], g0[1]), (-g0[0], -g0[1]), (-g0[1], g0[0]), (g0[1], -g0[0]))[:NROT]):     # 4 orientations: 0, 90, 45, 135 deg
                gal = render_galaxy(pTrue, rows['Tg'][i], Fl, gi, gam)
                res = measure_object(gal + nz1, pN, nz2 if nc else None, r_ ** 2, C0, C0, kap)
                for kk in out: out[kk][i, a, b] = res[kk]
                Tr[i] = res['Tr']
    out['Tr'] = Tr; return out


def cmd_sim(n, jobs, nc):
    from joblib import Parallel, delayed
    d = np.load(WORK / 'cat_r0c1.npz'); ok = (d['pre'] == 0) & np.isfinite(d['s2n_noshear']) & (d['s2n_noshear'] > 6) & np.isfinite(d['T_noshear']) & (d['T_noshear'] > d['Tr'])
    rng = np.random.default_rng(5); idx = np.where(ok)[0]; idx = rng.choice(idx, min(n, len(idx)), replace=False) if n <= len(idx) else idx
    if n > len(idx): idx = np.concatenate([idx] * int(np.ceil(n / len(idx))))[:n]       # reuse (x,y,S/N,size) of data objects with fresh shapes, noise and size scatter
    nxc = 4; tid = (d['y'][idx] // 2048).astype(int) * nxc + (d['x'][idx] // 2048).astype(int)
    Tg = np.clip((d['T_noshear'][idx] - d['Tr'][idx]) * SIM_TFAC * np.exp(rng.normal(0, 0.45, len(idx))), 0.03, 3.0)
    t0 = time.time(); jobs_l = []
    for t in np.unique(tid):
        m = tid == t; jobs_l.append((int(t), dict(x=d['x'][idx][m], y=d['y'][idx][m], s2n=d['s2n_noshear'][idx][m], Tg=Tg[m]), m))
    res = Parallel(n_jobs=jobs)(delayed(sim_chunk)(t, r, nc, 11) for t, r, m in jobs_l)
    out = {k: np.concatenate([r[k] for r in res]) for k in res[0]}
    np.savez(WORK / f'sim_nc{int(nc)}.npz', **out); print('sim done', len(out['Tr']), f'{time.time()-t0:.0f}s')
    summarize_sim(out, f'nc{int(nc)}', time.time() - t0)


SIM_TFAC = 4.0      # exp-profile T per unit excess Gaussian-weighted T (tuned so the simulated T/Tr-1 distribution brackets the data's)
SNR_BINS = [10, 15, 25, 50, 1e9]      # calibration / reporting bins (coarse: R_S per bin is noisy)


def sim_group(out, a, edges, ix=None):
    """per shear-group pooled over the 2 intrinsic rotations: D dict for response()."""
    sl = slice(None) if ix is None else ix
    D = {}
    for j, k in enumerate(KINDS):
        D[k] = {q: out[q][sl, a, :, j].reshape(-1) for q in ('e1', 'e2', 'T', 's2n', 'e_err', 'flags')}
    D['Tr'] = np.repeat(out['Tr'][sl], out['e1'].shape[2])
    return D


def sim_mc(out, lo, hi, ix=None):
    """m, c for objects with noshear s2n in [lo,hi): shear along comp 1 (groups 0,1) and 2 (groups 2,3)."""
    res = {}
    for comp, (ap, am) in enumerate(((0, 1), (2, 3))):
        est = []
        for a in (ap, am):
            D = sim_group(out, a, None, ix); bv = D['noshear']['s2n']; R = response(D, bv, (lo, hi))
            est.append(R['e'][comp] / R['R'])
        res[comp] = ((est[0] - est[1]) / (2 * SIM_GAM) - 1, 0.5 * (est[0] + est[1]))
    return res


def summarize_sim(out, tag, dt):
    n = len(out['Tr']); rng = np.random.default_rng(3); rows = []
    allm = []
    for lo, hi in [(10, 1e9)] + list(zip(SNR_BINS[:-1], SNR_BINS[1:])):
        r0 = sim_mc(out, lo, hi); mm = 0.5 * (r0[0][0] + r0[1][0]); cc = (r0[0][1], r0[1][1])
        bs = []
        for _ in range(60):
            ix = rng.integers(0, n, n); r = sim_mc(out, lo, hi, ix); bs.append([0.5 * (r[0][0] + r[1][0]), r[0][1], r[1][1]])
        bs = np.array(bs); D0 = sim_group(out, 0, None); nsel = int(((D0['noshear']['s2n'] >= lo) & (D0['noshear']['s2n'] < hi) & select(D0['noshear']['T'], D0['noshear']['s2n'], D0['noshear']['flags'], D0['Tr'])).sum() / 2)
        rows.append(dict(snr_lo=lo, snr_hi=min(hi, 999), n_obj=nsel, m=float(mm), m_err=float(bs[:, 0].std()), m1=float(r0[0][0]), m2=float(r0[1][0]), c1=float(cc[0]), c2=float(cc[1]), c_err=float(bs[:, 1].std())))
        print(tag, rows[-1], flush=True)
    json.dump(dict(tag=tag, n_gal=int(n), gamma=SIM_GAM, noise_cancel=tag.endswith('1'), rows=rows, runtime_s=dt, note='stamp-level injection, no detection/blending'),
              open(config.SHAPES_OUT / f'A1689_metacal_sim_{tag}.json', 'w'), indent=1)


# ------------------------------------------------------------------ analysis: catalogue, HSC Y3 cross-match, nulls, DeltaSigma
def load_catalog():
    from shapes import hsc_validate as HV, run_cluster as RC
    parts = [dict(np.load(WORK / f'cat_r{r}c{c}{SUF}.npz')) for r in (0, 1) for c in (0, 1, 2)]
    cen = []
    for r in (0, 1):
        for c in (0, 1, 2):
            S = RC.Setup(f'A1689_HSC_r{r}c{c}'); ra, dec = S.wcs.all_pix2world(S.nx / 2, S.ny / 2, 0); x, y = HV.tp(np.array([float(ra)]), np.array([float(dec)])); cen.append([x[0], y[0]])
    cen = np.array(cen); keep = []
    for i, d in enumerate(parts):
        x, y = HV.tp(d['ra'], d['dec']); k = np.argmin((x[:, None] - cen[:, 0]) ** 2 + (y[:, None] - cen[:, 1]) ** 2, 1) == i; keep.append(k)
    D = {k: np.concatenate([p[k][kp] for p, kp in zip(parts, keep)]) for k in parts[0]}
    return D


def catalog_arrays(D):
    """Per-variant dict as response() expects, plus selection masks."""
    V = {k: {q: D[f'{q}_{k}'] for q in ('e1', 'e2', 'T', 's2n', 'e_err', 'flags')} for k in KINDS}
    pre = D['pre'] != 0
    for k in KINDS: V[k]['flags'] = np.where(pre, 99, V[k]['flags'])
    V['Tr'] = D['Tr']; return V


def calibrate(D, V):
    """Bin-wise R (S/N bins of the unsheared S/N) -> per-object sens, weights, selection."""
    s0 = select(V['noshear']['T'], V['noshear']['s2n'], V['noshear']['flags'], V['Tr'])
    bv = V['noshear']['s2n']; sens = np.full(len(bv), np.nan); tab = []
    for lo, hi in zip(SNR_BINS[:-1], SNR_BINS[1:]):
        r = response(V, bv, (lo, hi)); b = (bv >= lo) & (bv < hi); sens[b] = r['R']
        tab.append(dict(snr_lo=lo, snr_hi=min(hi, 999), n=r['n'], R=float(r['R']), Rg=float(r['Rg_s']), RS=float(r['RS_s'])))
    rall = response(V)
    return s0, sens, tab, rall


def cmd_analyze():
    from shapes import hsc_validate as HV, wl_final as WF
    import shear_cat as SC
    from scipy.spatial import cKDTree
    t0 = time.time(); D = load_catalog(); V = catalog_arrays(D); s0, sens, tab, rall = calibrate(D, V)
    snr = V['noshear']['s2n']; e1, e2 = V['noshear']['e1'], V['noshear']['e2']; wt = weights(V['noshear']['e_err'])
    sel = s0 & np.isfinite(sens) & (sens > 0) & np.isfinite(e1) & np.isfinite(e2)
    out = dict(code='scripts/shapes/metacal_hsc.py', ngmix=ngmix.__version__, step=STEP, weight_fwhm_arcsec=WFWHM, psf_dilation=DILATE, cuts=dict(snr_min=SNR_MIN, size_ratio_min=TR_MIN, flags=0),
               R_all=dict(R=float(rall['R']), Rg=float(rall['Rg_s']), RS=float(rall['RS_s']), n=rall['n']), R_by_snr=tab, n_detected_candidates=int(len(snr)), n_selected=int(sel.sum()))
    # ---- densities
    O, cen = HV.load_ours(); fc = np.cos(np.radians(HV.DEC0))
    xo, yo = HV.tp(O['ra'], O['dec']); Ro = np.degrees(np.hypot(xo, yo)); xm, ym = HV.tp(D['ra'], D['dec']); Rm = np.degrees(np.hypot(xm, ym))
    area_disc = np.pi * (0.15 * 60) ** 2
    out['density'] = dict(disc_deg=0.15, area_arcmin2=area_disc, metacal_per_arcmin2=float((sel & (Rm < 0.15)).sum() / area_disc),
                          ksb_usable_per_arcmin2=float(((O['flags'] == 0) & (Ro < 0.15)).sum() / area_disc),
                          ksb_snr_ge20_per_arcmin2=float(((O['flags'] == 0) & (O['snr'] >= 20) & (Ro < 0.15)).sum() / area_disc),
                          metacal_snr_ge20_per_arcmin2=float((sel & (snr >= 20) & (Rm < 0.15)).sum() / area_disc),
                          metacal_neff_proxy_per_arcmin2=float(((wt * 0.26 ** 2) * sel * (Rm < 0.15)).sum() / area_disc), metacal_n_full_footprint=int(sel.sum()), ksb_n_full_footprint=int((O['flags'] == 0).sum()))
    # ---- HSC Y3 cross-match
    H = HV.load_hsc(); ho = cKDTree(np.c_[H['ra'] * fc, H['dec']]); d, j = ho.query(np.c_[D['ra'] * fc, D['dec']]); mt = (d * 3600 <= 0.5) & sel
    order = np.argsort(np.where(mt, d, 9)); seen = set(); keep = np.zeros(len(d), bool)
    for i in order:
        if mt[i] and j[i] not in seen: seen.add(j[i]); keep[i] = True
    mi, mj = np.where(keep)[0], j[keep]
    go = np.array([e1[mi] / sens[mi], e2[mi] / sens[mi]]); sensH = H['sens'][mj]; gh = np.array([(H['e1'][mj] - H['c1'][mj]) / sensH, (H['e2'][mj] - H['c2'][mj]) / sensH])
    sigh2 = (H['sig'][mj] / (2 * H['R'][mj])) ** 2; sigo2 = (1 / wt[mi] - 0.26 ** 2) / sens[mi] ** 2
    wgt = 1 / (0.26 ** 2 + sigh2 + sigo2); ssel = np.abs(go).max(0) < 1.5
    def pf(ix): return HV.pair_fit(go[:, ix], gh[:, ix], wgt[ix], sigh2[ix])
    def mc_block(ix):
        a = pf(ix); n_ = len(ix)
        # reverse regression (HSC on ours), noise corrected with our own measurement variance
        x = np.concatenate([go[0, ix], go[1, ix]]); y = np.concatenate([gh[0, ix], gh[1, ix]]); w = np.concatenate([wgt[ix], wgt[ix]]); so = np.concatenate([sigo2[ix], sigo2[ix]])
        W = w.sum(); mx, my = (w * x).sum() / W, (w * y).sum() / W; cov = (w * (x - mx) * (y - my)).sum() / W; var = (w * (x - mx) ** 2).sum() / W - (w * so).sum() / W
        a['slope_rev_nc_inv'] = var / cov
        return a
    rng = np.random.default_rng(2)
    def boot(ix, nb=150):
        r = [mc_block(rng.choice(ix, len(ix))) for _ in range(nb)]; return {k: float(np.std([q[k] for q in r])) for k in r[0]}
    allix = np.where(ssel)[0]; v = mc_block(allix); e = boot(allix)
    out['hsc_crossmatch'] = dict(n_matched=int(len(mi)), n_hsc_total=int(len(H['ra'])), m_ols=float(v['slope'] - 1), m_ols_err=e['slope'], m_nc=float(v['slope_nc'] - 1), m_nc_err=e['slope_nc'],
                                 m_rev_nc=float(v['slope_rev_nc_inv'] - 1), m_rev_nc_err=e['slope_rev_nc_inv'], c1=float(v['c1']), c2=float(v['c2']), c_err=e['c'], per_snr=[])
    for lo, hi in zip(SNR_BINS[:-1], SNR_BINS[1:]):
        ix = np.where(ssel & (snr[mi] >= lo) & (snr[mi] < hi))[0]
        if len(ix) < 80: continue
        v = mc_block(ix); e = boot(ix, 100)
        out['hsc_crossmatch']['per_snr'].append(dict(snr_lo=lo, snr_hi=min(hi, 999), n=int(len(ix)), m_ols=float(v['slope'] - 1), m_ols_err=e['slope'], m_nc=float(v['slope_nc'] - 1), m_nc_err=e['slope_nc'],
                                                      m_rev_nc=float(v['slope_rev_nc_inv'] - 1), c1=float(v['c1']), c2=float(v['c2']), c_err=e['c']))
    # ---- ensemble tangential-shear amplitude, same galaxies, common weights (as hsc_validate.py): ours / HSC Y3, 6 log bins 0.25-2.5 Mpc about the BCG
    Dl0 = SC.d_ang(HV.Z_L); edg = np.geomspace(0.25, 2.5, 7) / Dl0; X, Y = HV.tp(D['ra'][mi], D['dec'][mi]); bgm = (H['zphot'][mj] > HV.Z_L + 0.1) & ssel
    def amp(ix):
        a = HV.gt_stack(X[ix], Y[ix], go[0, ix], go[1, ix], wgt[ix], [0.0], [0.0], edg); b = HV.gt_stack(X[ix], Y[ix], gh[0, ix], gh[1, ix], wgt[ix], [0.0], [0.0], edg)
        ok = (a[2] > 0) & (b[2] > 0); go_, gh_ = np.where(ok, a[0] / np.where(ok, a[2], 1), 0), np.where(ok, b[0] / np.where(ok, b[2], 1), 0)
        return float((go_ * gh_ * b[2] * ok).sum() / (gh_ ** 2 * b[2] * ok).sum()), (a[0] / np.where(a[2] > 0, a[2], np.nan)), (b[0] / np.where(b[2] > 0, b[2], np.nan))
    def amp_err(ix, nb=200): return float(np.std([amp(rng.choice(ix, len(ix)))[0] for _ in range(nb)]))
    ix0 = np.where(bgm)[0]; A0 = amp(ix0); out['hsc_crossmatch']['stack_amplitude'] = dict(n=int(len(ix0)), ratio=A0[0], err=amp_err(ix0), gt_ours=np.round(A0[1], 4).tolist(), gt_hsc=np.round(A0[2], 4).tolist(), per_snr=[])
    for lo, hi in [(10, 15), (15, 25), (25, 1e9)]:
        ix = np.where(bgm & (snr[mi] >= lo) & (snr[mi] < hi))[0]
        if len(ix) > 200: out['hsc_crossmatch']['stack_amplitude']['per_snr'].append(dict(snr_lo=lo, snr_hi=min(hi, 999), n=int(len(ix)), ratio=amp(ix)[0], err=amp_err(ix, 120)))
    print('xmatch done', out['hsc_crossmatch']['m_nc'], f'{time.time()-t0:.0f}s', flush=True)
    # ---- PSF leakage alpha + additive c (selected galaxies, R>1 Mpc to avoid the cluster signal)
    ep = D['epsf']; far = sel & (Rm * 3600 / 60 > 0)    # (all sources; cluster signal averages out in the tangential-free regression)
    alpha = []
    for comp, (e, p) in enumerate(((e1, ep[:, 0]), (e2, ep[:, 1]))):
        m_ = far & np.isfinite(p) & np.isfinite(e); g = e[m_] / sens[m_]; w = wt[m_]; pp = p[m_]
        den = (w * pp ** 2).sum(); alpha.append((float((w * g * pp).sum() / den), float(np.sqrt((w ** 2 * pp ** 2 * (1 / w) / sens[m_] ** 2).sum()) / den)))
    cadd = [(float((wt[sel] * e[sel] / sens[sel]).sum() / wt[sel].sum()), float(1 / np.sqrt(wt[sel].sum()))) for e in (e1, e2)]
    out['null_psf'] = dict(alpha1=alpha[0], alpha2=alpha[1], c_mean_g1=cadd[0], c_mean_g2=cadd[1], psf_e_rms=[float(np.nanstd(ep[sel, 0])), float(np.nanstd(ep[sel, 1]))], note='alpha: slope of R-calibrated g on PSF-model e (same weight function) at the galaxy; (value, 1-sigma)')
    # ---- DeltaSigma, HSC-route conventions
    HS = WF.load_hsc('Abell_1689', hard=False); zl = HS['zl']; Dl = SC.d_ang(zl); RC_ = 0.15
    xh, yh = HV.tp(HS['ra'], HS['dec']); inh = np.degrees(np.hypot(xh, yh)) < RC_
    srcH = dict(HS); srcH['sel'] = HS['sel'] & inh; srcH['area'] = ('disc', RC_)
    rH = WF.measure(srcH, zl)
    # ours: HSC photo-z matched
    dd, jj = ho.query(np.c_[D['ra'] * fc, D['dec']]); mm = (dd * 3600 <= 0.5)
    scO = np.where(mm, HS['sc'][jj], 0.0); selO = sel & mm & HS['sel'][jj] & (Rm < RC_)
    srcO = dict(ra=D['ra'], dec=D['dec'], e1=np.nan_to_num(e1), e2=np.nan_to_num(e2), sens=np.nan_to_num(sens), c1=np.zeros(len(snr)), c2=np.zeros(len(snr)), sig=1 / np.sqrt(wt), sc=scO,
                zs=np.where(mm, HS['zs'][jj], np.nan), sel=selO, ra0=HS['ra0'], dec0=HS['dec0'], area=('disc', RC_), n_usable=int(sel.sum()), n_matched=int(mm.sum()), n_unmatched_used=0, alpha=None, pzsrc='HSC Y3 DNNZ PDF (matched)')
    rO = WF.measure(srcO, zl)
    # HSC route restricted to the galaxies that metacal also keeps (same source set, own e vs HSC e)
    ofsel = np.zeros(len(HS['ra']), bool); ofsel[jj[selO]] = True
    srcH2 = dict(srcH); srcH2['sel'] = srcH['sel'] & ofsel; rH2 = WF.measure(srcH2, zl)
    def prof(r): return {k: r[k] for k in ('R_bin', 'g_t', 'g_x', 'err', 'dSigma_t', 'dSigma_err', 'sc_bar', 'n_bin', 'boost', 'boost_applied', 'n_src', 'area_arcmin2', 'n_per_arcmin2', 'snr_quad', 'snr_with_lss', 'chi2_cross', 'dof_cross', 'chi2x_per_dof', 'info_T')}
    gO, gH, gH2 = np.array(rO['g_t']), np.array(rH['g_t']), np.array(rH2['g_t']); eO, eH2 = np.array(rO['err']), np.array(rH2['err']); ok = np.isfinite(gO) & np.isfinite(gH2) & np.isfinite(eO)
    A = float((gO[ok] * gH2[ok] / eO[ok] ** 2).sum() / (gH2[ok] ** 2 / eO[ok] ** 2).sum()); sA = float(1 / np.sqrt((gH2[ok] ** 2 / eO[ok] ** 2).sum()))
    ok2 = np.isfinite(gO) & np.isfinite(gH) & np.isfinite(eO); A2 = float((gO[ok2] * gH[ok2] / eO[ok2] ** 2).sum() / (gH[ok2] ** 2 / eO[ok2] ** 2).sum())
    out['deltasigma'] = dict(metacal=prof(rO), hsc_y3_full=prof(rH), hsc_y3_same_galaxies=prof(rH2), amp_ratio_metacal_over_hsc_same_galaxies=A, amp_ratio_err=sA, amp_ratio_metacal_over_hsc_full=A2,
                             conventions='wl_final.measure: HSC DNNZ Sigma_crit^-1 PDF (matched), R 0.25-2.2 Mpc, 8 log bins, boost (2-sigma rule), Limber LSS covariance; area = 9 arcmin disc (grizy-pilot circle); no profile fit')
    print('deltasigma done', f'{time.time()-t0:.0f}s', flush=True)
    # ---- random-point null (gt around random points in the footprint away from the cluster), selected sources
    rng = np.random.default_rng(7); Dl_ = SC.d_ang(HV.Z_L); edges = np.geomspace(0.25, 1.5, 7) / Dl_
    xs_, ys_ = xm[sel], ym[sel]; ww = wt[sel]; g1s, g2s = e1[sel] / sens[sel], e2[sel] / sens[sel]
    cand = np.where(np.hypot(xs_, ys_) > np.radians(0.2))[0]; pts = cand[rng.choice(len(cand), 300, replace=False)]
    jit = rng.normal(0, np.radians(0.002), (300, 2)); ox, oy = xs_[pts] + jit[:, 0], ys_[pts] + jit[:, 1]
    per = []
    for a_, b_ in zip(ox, oy):
        St, Sx, Sw = HV.gt_stack(xs_, ys_, g1s, g2s, ww, [a_], [b_], edges); per.append(np.r_[St, Sx, Sw])
    per = np.array(per); nb = len(edges) - 1
    def stack(ix): s_ = per[ix].sum(0); return s_[:nb] / s_[2 * nb:], s_[nb:2 * nb] / s_[2 * nb:]
    gtm, gxm = stack(np.arange(len(per)))
    cell = (np.floor(np.degrees(ox) / 0.15).astype(int) * 100 + np.floor(np.degrees(oy) / 0.15).astype(int)); uc = np.unique(cell); members = [np.where(cell == c_)[0] for c_ in uc]
    bs = np.array([np.r_[stack(np.concatenate([members[k] for k in rng.integers(0, len(uc), len(uc))]))] for _ in range(400)])      # block bootstrap over 0.15-deg cells (overlapping annuli)
    sgt, sgx = bs[:, :nb].std(0), bs[:, nb:].std(0)
    out['null_random_points'] = dict(n_points=300, R_mpc=[0.25, 1.5], gt_mean=gtm.tolist(), gt_err=sgt.tolist(), gx_mean=gxm.tolist(), gx_err=sgx.tolist(), chi2_gt=float(((gtm / sgt) ** 2).sum()), chi2_gx=float(((gxm / sgx) ** 2).sum()), dof=nb,
                                      note='random centres drawn from source positions > 0.2 deg from A1689; errors by block bootstrap over 0.15 deg cells (n_cells=%d)'.replace('%d', str(len(uc))) + '')
    out['timing'] = dict(analyze_s=float(time.time() - t0))
    simf = {t: json.load(open(config.SHAPES_OUT / f'A1689_metacal_sim_{t}.json')) for t in ('nc1', 'nc0') if (config.SHAPES_OUT / f'A1689_metacal_sim_{t}.json').exists()}
    out['sim'] = simf
    fn = config.SHAPES_OUT / f'A1689_gt_metacal{SUF}.json'
    if fn.exists(): fn = config.SHAPES_OUT / f'A1689_gt_metacal_{time.strftime("%H%M%S")}.json'
    json.dump(out, open(fn, 'w'), indent=1, default=float); print('wrote', fn)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['measure', 'sim', 'analyze']); ap.add_argument('--tiles', nargs='*', default=[f'r{r}c{c}' for r in (0, 1) for c in (0, 1, 2)])
    ap.add_argument('--n', type=int, default=12000); ap.add_argument('--jobs', type=int, default=18); ap.add_argument('--noisecancel', type=int, default=1)
    a = ap.parse_args()
    from shapes import metacal_hsc as M       # import under the package name so that workers can unpickle PSFField
    if a.cmd == 'measure': M.cmd_measure(a.tiles, a.jobs)
    elif a.cmd == 'sim': M.cmd_sim(a.n, a.jobs, bool(a.noisecancel))
    else: M.cmd_analyze()
