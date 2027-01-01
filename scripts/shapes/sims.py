"""Image simulations (numpy only; GalSim is not installable on this Windows/Python 3.14 setup).

Sersic galaxies (elliptical, reduced-shear g applied to the source-plane coordinates, circularised half-light radius
r_h) convolved with a spatially varying elliptical Moffat PSF, point-sampled at pixel centres (the PSF is the *effective*
PSF including pixel + coadd resampling, as measured from stars), plus stars, sky and (optionally correlated) Gaussian noise.
Lensing convention: observed I(theta) = I_src(A theta), A = [[1-g1,-g2],[-g2,1+g1]] (magnification ignored), so
g1>0 elongates the image along x (+e1), matching e = (a^2-b^2)/(a^2+b^2) with e1>0 along x.
Shape noise cancellation: the same field (positions, fluxes, noise) is rendered with intrinsic orientations rotated by
90 deg, and with +/- g, so the response is estimated object by object.
"""
from dataclasses import dataclass, field, asdict
import numpy as np
from scipy.signal import fftconvolve
from scipy.ndimage import gaussian_filter


@dataclass
class SimConfig:
    npix: int = 3072
    pixscale: float = 0.2          # arcsec / pixel
    zp: float = 27.46              # AB zero point (counts)
    sigma_pix: float = 0.085       # per-pixel noise rms [counts] (after smoothing, if corr>0)
    noise_corr_sigma: float = 0.0  # gaussian smoothing (px) of white noise -> correlated noise
    noise_acf: str = ''            # path of a .npy 2D noise ACF (odd square, lag 0 at centre): overrides noise_corr_sigma
    sky: float = 50.0
    fwhm: float = 0.74             # arcsec, field-mean PSF FWHM
    moffat_beta: float = 3.5
    psf_ell_amp: float = 0.03      # amplitude of PSF e1,e2 quadratic variation
    psf_fwhm_var: float = 0.08     # fractional FWHM variation across the field
    gal_density: float = 60.0      # galaxies / arcmin^2 with mag_min<m<mag_max
    mag_min: float = 21.0
    mag_max: float = 27.0
    count_slope: float = 0.33      # dlogN/dm
    r_med24: float = 0.35          # median HLR (arcsec) at m=24
    r_slope: float = 0.10          # dlog10 r / dm (negative: fainter smaller)
    r_scatter_dex: float = 0.22
    e_rms: float = 0.22            # intrinsic |e| Rayleigh sigma
    star_density: float = 6.0      # per arcmin^2
    star_mag_min: float = 19.0
    star_mag_max: float = 22.8
    star_slope: float = 0.25
    over: int = 3
    psf_ell_sign: float = 1.0      # -1: flips PSF ellipticity pattern (null test)
    psf_rot90: bool = False        # rotate PSF ellipticity by 90 deg (null test)
    nser_choices: tuple = (0.8, 1.0, 1.5, 2.5, 4.0)
    nser_p: tuple = (.2, .4, .15, .15, .1)
    clump_frac: float = 0.0        # fraction of galaxy flux put in 3 compact off-centre knots (irregular/clumpy discs)
    r_scale: float = 1.0           # multiplies all galaxy sizes (size-distribution test)


def moffat_alpha(fwhm_pix, beta):
    return fwhm_pix / (2 * np.sqrt(2 ** (1 / beta) - 1))


def psf_params(cfg, x, y):
    """PSF (fwhm_pix, e1, e2) at pixel position(s) x,y: smooth quadratic variation."""
    u, v = 2 * x / cfg.npix - 1, 2 * y / cfg.npix - 1
    a = cfg.psf_ell_amp * cfg.psf_ell_sign
    e1 = a * (0.3 + 0.6 * u - 0.5 * v + 0.9 * (u * u - v * v) * 0.7)
    e2 = a * (-0.2 + 0.4 * v + 0.5 * u + 1.2 * u * v * 0.7)
    if cfg.psf_rot90:
        e1, e2 = -e1, -e2
    fw = cfg.fwhm / cfg.pixscale * (1 + cfg.psf_fwhm_var * (0.5 * u - 0.4 * v + 0.6 * (u * u + v * v) - 0.4))
    return fw, e1, e2


def moffat_grid(half, over, fwhm, e1, e2, beta, dx=0.0, dy=0.0):
    """Moffat PSF sampled at spacing 1/over on a (2*half*over+1)^2 grid, normalised to sum 1 (centred at dx,dy px)."""
    k = np.arange(-half * over, half * over + 1) / over
    X, Y = np.meshgrid(k - dx, k - dy)
    e = np.hypot(e1, e2)
    if e > 0:
        phi = 0.5 * np.arctan2(e2, e1)
        q = np.sqrt((1 - e) / (1 + e))
        c, s = np.cos(phi), np.sin(phi)
        u, v = c * X + s * Y, -s * X + c * Y
        r2 = (u * u * q + v * v / q)       # circularised: area preserved; e1>0 elongates along +x
    else:
        r2 = X * X + Y * Y
    a = moffat_alpha(fwhm, beta)
    P = (1 + r2 / a ** 2) ** (-beta)
    return P / P.sum()


def bn(n):
    return 2 * n - 1 / 3 + 0.009876 / n


def sersic_grid(half, over, flux, rh, n, e1, e2, g1, g2, dx, dy):
    k = np.arange(-half * over, half * over + 1) / over
    X, Y = np.meshgrid(k - dx, k - dy)
    # source-plane coordinates y = A theta
    Y1 = (1 - g1) * X - g2 * Y
    Y2 = -g2 * X + (1 + g1) * Y
    e = np.hypot(e1, e2)
    phi = 0.5 * np.arctan2(e2, e1)
    q = np.sqrt((1 - e) / (1 + e))
    c, s = np.cos(phi), np.sin(phi)
    u, v = c * Y1 + s * Y2, -s * Y1 + c * Y2
    rho = np.sqrt(u * u * q + v * v / q) / rh        # circularised HLR = rh
    I = np.exp(-bn(n) * (rho ** (1.0 / n) - 1))
    return flux * I / I.sum()


@dataclass
class Field:
    cfg: SimConfig
    gal: dict
    star: dict
    seed: int


def make_field(cfg, seed):
    rng = np.random.default_rng(seed)
    area = (cfg.npix * cfg.pixscale / 60) ** 2
    ng = rng.poisson(cfg.gal_density * area)
    # magnitude: p(m) ~ 10^(s m)
    s = cfg.count_slope * np.log(10)
    u = rng.random(ng)
    lo, hi = np.exp(s * cfg.mag_min), np.exp(s * cfg.mag_max)
    mag = np.log(lo + u * (hi - lo)) / s
    rh = 10 ** (np.log10(cfg.r_med24) - cfg.r_slope * (mag - 24) + cfg.r_scatter_dex * rng.standard_normal(ng))
    rh = np.clip(rh * cfg.r_scale, 0.08, 2.0) / cfg.pixscale
    nser = rng.choice(cfg.nser_choices, size=ng, p=cfg.nser_p)
    eabs = np.clip(rng.rayleigh(cfg.e_rms, ng), 0, 0.85)
    ph = rng.uniform(0, np.pi, ng)
    gal = dict(x=rng.uniform(0, cfg.npix, ng), y=rng.uniform(0, cfg.npix, ng), mag=mag, rh=rh, n=nser,
               e1=eabs * np.cos(2 * ph), e2=eabs * np.sin(2 * ph))
    ns = rng.poisson(cfg.star_density * area)
    s2 = cfg.star_slope * np.log(10)
    lo, hi = np.exp(s2 * cfg.star_mag_min), np.exp(s2 * cfg.star_mag_max)
    smag = np.log(lo + rng.random(ns) * (hi - lo)) / s2
    star = dict(x=rng.uniform(0, cfg.npix, ns), y=rng.uniform(0, cfg.npix, ns), mag=smag)
    return Field(cfg, gal, star, seed)


def _add(img, stamp, ix, iy, half):
    n = img.shape[0]
    x0, y0 = ix - half, iy - half
    xs, ys = max(0, x0), max(0, y0)
    xe, ye = min(n, x0 + stamp.shape[1]), min(n, y0 + stamp.shape[0])
    if xe <= xs or ye <= ys:
        return
    img[ys:ye, xs:xe] += stamp[ys - y0:ye - y0, xs - x0:xe - x0]


def render(field, g=(0.0, 0.0), rot90=False, noise_seed=None, with_stars=True, with_gals=True):
    """Return float32 image (sky + sources + noise).  g: (g1,g2) or a function (x_pix,y_pix)->(g1,g2) for shear fields."""
    cfg = field.cfg
    img = np.zeros((cfg.npix, cfg.npix), np.float64)
    over = cfg.over
    G = field.gal
    if with_gals:
        for i in range(len(G['x'])):
            x, y = G['x'][i], G['y'][i]
            ix, iy = int(round(x)), int(round(y))
            dx, dy = x - ix, y - iy
            fwhm, pe1, pe2 = psf_params(cfg, x, y)
            half = int(np.clip(np.ceil(5 * G['rh'][i] + 1.5 * fwhm), 14, 70))
            flux = 10 ** (-0.4 * (G['mag'][i] - cfg.zp))
            e1, e2 = (-G['e1'][i], -G['e2'][i]) if rot90 else (G['e1'][i], G['e2'][i])
            gi = g(x, y) if callable(g) else g
            cf = cfg.clump_frac
            gal = sersic_grid(half, over, flux * (1 - cf), G['rh'][i], G['n'][i], e1, e2, gi[0], gi[1], dx, dy)
            if cf > 0:   # knots: random source-plane offsets (rotated with the galaxy), mapped to the image plane by A^-1
                rk = np.random.default_rng(field.seed * 100003 + i)
                for _k in range(3):
                    o = rk.normal(0, 0.7 * G['rh'][i], 2)
                    if rot90:
                        o = np.array([-o[1], o[0]])
                    det = (1 - gi[0]) * (1 + gi[0]) - gi[1] ** 2
                    ix_o = ((1 + gi[0]) * o[0] + gi[1] * o[1]) / det
                    iy_o = (gi[1] * o[0] + (1 - gi[0]) * o[1]) / det
                    gal = gal + sersic_grid(half, over, flux * cf / 3, 0.25 * G['rh'][i], 1.0, 0.0, 0.0, gi[0], gi[1], dx + ix_o, dy + iy_o)
            psf = moffat_grid(int(np.ceil(4 * fwhm)) + 2, over, fwhm, pe1, pe2, cfg.moffat_beta)
            conv = fftconvolve(gal, psf, mode='same')
            st = conv[::over, ::over] * over * over   # point sample at pixel centres -> flux per pixel
            _add(img, st, ix, iy, half)
    S = field.star
    if with_stars:
        for i in range(len(S['x'])):
            x, y = S['x'][i], S['y'][i]
            ix, iy = int(round(x)), int(round(y))
            fwhm, pe1, pe2 = psf_params(cfg, x, y)
            half = int(np.ceil(5 * fwhm)) + 2
            flux = 10 ** (-0.4 * (S['mag'][i] - cfg.zp))
            psf = moffat_grid(half, over, fwhm, pe1, pe2, cfg.moffat_beta, x - ix, y - iy)
            st = psf[::over, ::over] * over * over
            _add(img, flux * st, ix, iy, (st.shape[0] - 1) // 2)
    rng = np.random.default_rng(field.seed * 1000 + 7 if noise_seed is None else noise_seed)
    nz = rng.standard_normal(img.shape)
    if cfg.noise_acf:
        nz = acf_noise(nz, cfg.noise_acf)
    elif cfg.noise_corr_sigma > 0:
        nz = gaussian_filter(nz, cfg.noise_corr_sigma)
        nz /= nz.std()
    img += cfg.sky + cfg.sigma_pix * nz
    return img.astype(np.float32)


_PSD = {}


def acf_noise(white, path):
    """Filter white noise so that its 2D autocorrelation equals the measured ACF (negative PSD values clipped)."""
    a = np.load(path)
    key = (path, white.shape)
    if key not in _PSD:
        r = a.shape[0] // 2
        full = np.zeros(white.shape)
        full[:a.shape[0], :a.shape[1]] = a
        full = np.roll(full, (-r, -r), (0, 1))                   # lag 0 -> [0,0]
        psd = np.fft.fft2(full).real
        _PSD[key] = np.sqrt(np.clip(psd, 0, None))
    out = np.fft.ifft2(np.fft.fft2(white) * _PSD[key]).real
    return out / out.std()
