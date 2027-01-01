"""Noise model for 60" beam-smoothed convergence maps. Units Mpc, Msun.

* sigma_crit(name): from sigma_crit_per_cluster.csv (Msun/pc^2 -> Msun/Mpc^2).
* 9 clusters with raw shapes: shape-noise Monte Carlo (random rotation of mean-subtracted ellipticities ->
  grid -> Kaiser-Squires (FFT, zero-padded) -> Gaussian 60" -> x Sigma_crit).  NOTE: this only approximates the
  KS gridding (their cell is ~32-33 image px, see shear/Processed_shear/summary.csv cell_px); here the
  cell is a fixed 15" and unoccupied cells are 0 (sum of e / mean galaxies per cell, i.e. unbiased white noise).
  Ellipticity is used directly as the shear estimate, as in significance_summary.csv.
* other clusters: analytic sigma_kappa = sigma_e / sqrt(4 pi n_gal sigma_G^2) x calibration (median MC/analytic).
"""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import ConvexHull

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

FWHM2SIG = 1 / (2 * np.sqrt(2 * np.log(2)))
NOISE_DIR = config.OUT_DIR / 'noise'
RAW = config.DATA_DIR / 'shear' / 'Raw Shear'
PROC = config.DATA_DIR / 'shear' / 'Processed_shear'
CELL_ARCMIN = 0.25
N_MC = 100
_cache = {}


# ------------------------------------------------------------------ Sigma_crit
def sigma_crit(name):
    """-> dict(value, alt, choice) in Msun/Mpc^2. eff if present; else zs1 if finite and z_l<0.7; else zs2.
    alt = the other of zs1/zs2 (systematic); for 'eff' alt = zs2 (or zs1)."""
    if 'sc' not in _cache:
        d = pd.read_csv(config.DATA_DIR / 'sigma_crit_per_cluster.csv')
        d['key'] = d.cluster.map(config._norm)
        _cache['sc'] = d.set_index('key')
    r = _cache['sc'].loc[config._norm(name)]
    f = 1e12
    z1, z2, eff = (r.Sigma_crit_zs1_Msun_pc2, r.Sigma_crit_zs2_Msun_pc2, r.Sigma_crit_eff_Msun_pc2)
    if np.isfinite(eff):
        v, alt, ch = eff, z2, 'eff'
    elif np.isfinite(z1) and r.z_l < 0.7:
        v, alt, ch = z1, z2, 'zs1'
    else:
        v, alt, ch = z2, (z1 if np.isfinite(z1) else z2), 'zs2'
    return dict(value=float(v) * f, alt=float(alt) * f, choice=ch)


# ------------------------------------------------------------------ helpers
def _tangent(ra, dec, ra0, dec0):
    """gnomonic projection -> (x East-positive-right, y North) in arcmin."""
    ra, dec, ra0, dec0 = map(np.radians, (ra, dec, ra0, dec0))
    cosc = np.sin(dec0) * np.sin(dec) + np.cos(dec0) * np.cos(dec) * np.cos(ra - ra0)
    x = np.cos(dec) * np.sin(ra - ra0) / cosc
    y = (np.cos(dec0) * np.sin(dec) - np.sin(dec0) * np.cos(dec) * np.cos(ra - ra0)) / cosc
    return np.degrees(x) * 60, np.degrees(y) * 60


def _density(xa, ya):
    """n_gal per arcmin^2 = N / convex-hull area of the positions."""
    return len(xa) / ConvexHull(np.c_[xa, ya]).volume


def _ks(g1, g2, pad):
    n = g1.shape[0]
    N = n * pad
    k1 = np.fft.fftfreq(N)[None, :]; k2 = np.fft.fftfreq(N)[:, None]
    k2s = k1 ** 2 + k2 ** 2; k2s[0, 0] = 1
    G1 = np.fft.fft2(g1, (N, N)); G2 = np.fft.fft2(g2, (N, N))
    K = ((k1 ** 2 - k2 ** 2) * G1 + 2 * k1 * k2 * G2) / k2s
    K[0, 0] = 0
    return np.fft.ifft2(K).real[:n, :n]


def _sigma_analytic_kappa(n_gal, sigma_e):
    sg = config.FWHM_ARCSEC / 60.0 * FWHM2SIG
    return sigma_e / np.sqrt(4 * np.pi * n_gal * sg ** 2)


def _raw_clusters():
    s = pd.read_csv(RAW / 'summary.csv'); s['key'] = s.cluster.map(config._norm)
    return s.set_index('key')


# ------------------------------------------------------------------ Monte Carlo (9 clusters)
def run_mc(row, n_real=N_MC, seed=0):
    """Shape-noise MC for one raw-shape cluster -> dict(sigma_map (Msun/Mpc^2, map grid), sigma_med_inner,
    r_mpc, xi, n_gal_arcmin2, ...). Saves outputs/noise/<cluster>.npz."""
    key = config._norm(row['name'])
    sm = _raw_clusters().loc[key]
    g = pd.read_csv(RAW / f"galaxies_{sm.cluster}.csv")
    sn = pd.read_csv(RAW / 'significance_summary.csv'); sn['key'] = sn.cluster.map(config._norm)
    sn = sn.set_index('key').loc[key]
    rng = np.random.default_rng(seed)
    # background sample: matched (photo-z) galaxies, behind the lens, subsampled to n_bg of significance_summary
    bg = g[g.matched & (g.z_peak > row['z'] + 0.1)]
    nbg = int(sn.n_bg)
    if len(bg) >= nbg:
        bg = bg.iloc[np.sort(rng.choice(len(bg), nbg, replace=False))]
    x, y = _tangent(bg.RA.values, bg.Dec.values, sm.centre_ra, sm.centre_dec)
    e1 = bg.e1.values - sm.mean_e1; e2 = bg.e2.values - sm.mean_e2
    fov = row['fov_arcmin']; nc = int(round(fov / CELL_ARCMIN))
    ix = np.floor((x + fov / 2) / CELL_ARCMIN).astype(int); iy = np.floor((y + fov / 2) / CELL_ARCMIN).astype(int)
    ok = (ix >= 0) & (ix < nc) & (iy >= 0) & (iy < nc)
    ix, iy, e1, e2 = ix[ok], iy[ok], e1[ok], e2[ok]
    n_in = ok.sum(); mean_per_cell = n_in / nc ** 2
    sc = sigma_crit(row['name'])
    sig_cells = config.FWHM_ARCSEC / 60.0 * FWHM2SIG / CELL_ARCMIN
    s1 = np.zeros((nc, nc)); s2 = np.zeros((nc, nc)); acf = np.zeros((nc, nc))
    inner = np.zeros((nc, nc), bool); m = int(round(1.0 / CELL_ARCMIN)); inner[m:-m, m:-m] = True   # 1' border off
    for _ in range(n_real):
        a = rng.uniform(0, 2 * np.pi, n_in); c, s = np.cos(2 * a), np.sin(2 * a)   # e rotates by 2*phi
        r1, r2 = e1 * c - e2 * s, e1 * s + e2 * c
        G1 = np.zeros((nc, nc)); G2 = np.zeros((nc, nc))
        np.add.at(G1, (iy, ix), r1); np.add.at(G2, (iy, ix), r2)
        k = _ks(G1 / mean_per_cell, G2 / mean_per_cell, 2)
        k = gaussian_filter(k, sig_cells, mode='constant')
        s1 += k; s2 += k * k
        kk = np.where(inner, k - k[inner].mean(), 0.0)
        F = np.fft.fft2(kk, (2 * nc, 2 * nc)); acf += np.fft.ifft2(np.abs(F) ** 2).real[:nc, :nc]
    var = s2 / n_real - (s1 / n_real) ** 2
    sig_k = np.sqrt(var) * sc['value']                       # Msun/Mpc^2 on the cell grid
    sig_med = float(np.median(sig_k[inner]))
    # azimuthal xi(r): use the (nc x nc) quadrant of the periodic-free ACF (lag >= 0), mirror-symmetric
    lag = np.arange(nc); rr = np.hypot(lag[:, None], lag[None, :]) * CELL_ARCMIN
    norm = acf[0, 0]
    bins = np.arange(0, 2.5 * config.FWHM_ARCSEC / 60 + 1e-9, CELL_ARCMIN)
    ib = np.digitize(rr.ravel(), bins) - 1
    xi = np.array([acf.ravel()[ib == i].mean() / norm if (ib == i).any() else np.nan for i in range(len(bins) - 1)])
    rb = 0.5 * (bins[1:] + bins[:-1]); rb[0] = 0.0; xi[0] = 1.0
    ang_mpc = np.radians(1 / 60) * config.COSMO.angular_diameter_distance(row['z']).value   # Mpc/arcmin
    # resample sigma map to the map pixel grid
    n = int(row['npix']); pa = row['pix_arcsec'] / 60.0
    cm = (np.arange(n) - (n - 1) / 2) * pa                      # arcmin from map centre
    cc = (cm + fov / 2) / CELL_ARCMIN - 0.5
    Y, X = np.meshgrid(cc, cc, indexing='ij')
    sig_map = map_coordinates(sig_k, [Y, X], order=1, mode='nearest')
    n_gal = _density(x[ok], y[ok])
    out = dict(sigma_map=sig_map.astype(np.float32), sigma_med_inner=sig_med, r_mpc=rb * ang_mpc, xi=xi,
               n_gal_arcmin2=float(n_gal), sigma_e=float(sn.shape_noise_per_comp), sigma_crit=sc['value'],
               sigma_crit_choice=sc['choice'], n_used=int(n_in))
    NOISE_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(NOISE_DIR / f"{row['name']}.npz", **out)
    return out


def _pos_density(path, scale):
    """n_gal/arcmin^2 from positions only (RA/Dec if present, else x_fit/y_fit * scale[arcmin/px])."""
    c = pd.read_csv(path, usecols=lambda n: n in ('RA', 'Dec', 'x_fit', 'y_fit')).dropna()
    if 'RA' in c:
        x, y = _tangent(c.RA.values, c.Dec.values, c.RA.median(), c.Dec.median())
        return _density(x, y)
    return _density(c.x_fit.values * scale, c.y_fit.values * scale)


def _pixel_scale(pos):
    """arcmin per image px, from files having both RA/Dec and x_fit/y_fit (median hull-area ratio)."""
    out = []
    for p in pos.values():
        c = pd.read_csv(p, usecols=lambda n: n in ('RA', 'Dec', 'x_fit', 'y_fit')).dropna()
        if 'RA' in c:
            x, y = _tangent(c.RA.values, c.Dec.values, c.RA.median(), c.Dec.median())
            out.append(np.sqrt(ConvexHull(np.c_[x, y]).volume / ConvexHull(np.c_[c.x_fit, c.y_fit]).volume))
    return float(np.median(out))


# ------------------------------------------------------------------ table (all 56 clusters)
def build_noise_table(force=False):
    """Per-cluster scalar noise. Cached to outputs/noise/noise_table.csv.
    Columns: cluster, source (mc / analytic_pos / analytic_median), n_gal, sigma_e, sigma_kappa_analytic,
    sigma_msun_mpc2, sigma_crit, sigma_crit_choice, sigma_msun_mpc2_alt, calib, sigma_mc, ratio."""
    f = NOISE_DIR / 'noise_table.csv'
    if f.exists() and not force:
        return pd.read_csv(f)
    NOISE_DIR.mkdir(parents=True, exist_ok=True)
    t = config.build_cluster_table()
    raw = _raw_clusters(); raw_keys = set(raw.index)
    pos = {}
    for p in PROC.glob('photometry_with_shear_*.csv'):
        pos[config._norm(p.stem[len('photometry_with_shear_'):])] = p
    sn = pd.read_csv(RAW / 'significance_summary.csv')
    sigma_e = float(np.median(sn.shape_noise_per_comp))
    scale = _pixel_scale(pos)
    rows = []
    for _, r in t.iterrows():
        k = config._norm(r['name']); sc = sigma_crit(r['name'])
        d = dict(cluster=r['name'], sigma_crit=sc['value'], sigma_crit_choice=sc['choice'],
                 sigma_crit_alt=sc['alt'], sigma_e=sigma_e, n_gal=np.nan, sigma_mc=np.nan)
        if k in raw_keys:
            mc = run_mc(r.to_dict())
            d.update(source='mc', n_gal=mc['n_gal_arcmin2'], sigma_e=mc['sigma_e'], sigma_mc=mc['sigma_med_inner'])
        elif k in pos:
            d.update(source='analytic_pos', n_gal=_pos_density(pos[k], scale))
        else:
            d.update(source='analytic_median')
        rows.append(d)
    df = pd.DataFrame(rows)
    med = df.loc[df.source != 'analytic_median', 'n_gal'].median()
    df.loc[df.source == 'analytic_median', 'n_gal'] = med
    df['sigma_kappa_analytic'] = _sigma_analytic_kappa(df.n_gal, df.sigma_e)
    df['sigma_analytic_msun_mpc2'] = df.sigma_kappa_analytic * df.sigma_crit
    mcm = df.source == 'mc'
    df['ratio'] = df.sigma_mc / df.sigma_analytic_msun_mpc2
    calib = float(np.median(df.loc[mcm, 'ratio']))
    df['calib'] = calib
    df['sigma_msun_mpc2'] = np.where(mcm, df.sigma_mc, calib * df.sigma_analytic_msun_mpc2)
    df['sigma_msun_mpc2_alt'] = df.sigma_msun_mpc2 * df.sigma_crit_alt / df.sigma_crit
    df.to_csv(f, index=False)
    return df


def sigma_for(row):
    """scalar smoothed-map noise rms [Msun/Mpc^2] for a cluster row (and its Sigma_crit choice)."""
    df = build_noise_table().set_index('cluster')
    r = df.loc[row['name']]
    return float(r.sigma_msun_mpc2), r.sigma_crit_choice


def xi_for(row):
    """(r_mpc, xi) from MC if available, else Gaussian kernel exp(-r^2/(4 s_b^2)) with s_b = FWHM/2.355."""
    f = NOISE_DIR / f"{row['name']}.npz"
    if f.exists():
        d = np.load(f); return d['r_mpc'], d['xi']
    sb = row['fwhm_pix'] * row['pix_mpc'] * FWHM2SIG
    r = np.linspace(0, 6 * sb, 200)
    return r, np.exp(-r ** 2 / (4 * sb ** 2))


# ------------------------------------------------------------------ covariance
def noise_cov(points_xy_mpc, sigma_i, xi, f_lss=None):
    """C_ij = xi(r_ij) sigma_i sigma_j + 1e-8 sigma^2 jitter (+ LSS hook, zero for now).
    xi: callable(r), (r_grid, xi_grid) tuple, or float fwhm_mpc (Gaussian-smoothed white noise)."""
    p = np.asarray(points_xy_mpc, float)
    s = np.broadcast_to(np.asarray(sigma_i, float), (len(p),))
    r = np.sqrt(((p[:, None, :] - p[None, :, :]) ** 2).sum(-1))
    if callable(xi):
        K = xi(r)
    elif isinstance(xi, (tuple, list)):
        K = np.interp(r, xi[0], xi[1], right=0.0)
    else:
        sb = float(xi) * FWHM2SIG
        K = np.exp(-r ** 2 / (4 * sb ** 2))
    C = K * s[:, None] * s[None, :]
    C += 1e-8 * np.diag(s ** 2)
    return C + lss_cov(p, f_lss)


def lss_cov(points_xy_mpc, f_lss=None):
    """TODO (rung 3): large-scale-structure covariance. Returns zero for now."""
    return 0.0


def make_noise_realisation(grid_shape, sigma_pix_smoothed, fwhm_pix, rng):
    """White noise smoothed by the Gaussian beam, rescaled to the requested smoothed rms."""
    w = rng.standard_normal(grid_shape)
    s = gaussian_filter(w, fwhm_pix * FWHM2SIG, mode='wrap')
    return s * (sigma_pix_smoothed / s.std())


# =====================================================================================================
# RECIPE NOISE MODEL (the map recipe: 80x80 mean-gamma grid -> KS (no pad) -> bilinear -> Gaussian)
# =====================================================================================================
NBIN = 80
SIGMA_PX_500 = 8.0
RECIPE_DIR = NOISE_DIR


def interp_matrix(nin, nout):
    """Linear interpolation operator B (nout x nin): RegularGridInterpolator on linspace(0,1,nin) -> linspace(0,1,nout)."""
    t = np.linspace(0, 1, nout) * (nin - 1)
    i0 = np.minimum(np.floor(t).astype(int), nin - 2)
    f = t - i0
    B = np.zeros((nout, nin)); r = np.arange(nout)
    B[r, i0] = 1 - f; B[r, i0 + 1] = f
    return B


def _ks_recipe(g1, g2):
    """Kaiser-Squires inversion of the map recipe: mean-subtracted, FFT, no padding, indexing 'ij' (axis0 = x)."""
    a = g1 - np.nanmean(g1); b = g2 - np.nanmean(g2)
    gf = np.fft.fft2(a + 1j * b)
    lx, ly = np.meshgrid(np.fft.fftfreq(a.shape[0]), np.fft.fftfreq(a.shape[1]), indexing='ij')
    D = (lx ** 2 - ly ** 2 + 2j * lx * ly) / (lx ** 2 + ly ** 2 + 1e-12)
    return np.real(np.fft.ifft2(np.conjugate(D) * gf))


def recipe_sigma_px(npix):
    """Gaussian sigma in px. Assumption: the sigma=8 px is for 500-px maps; scaled by npix/500 otherwise."""
    return SIGMA_PX_500 * npix / 500.0


def recipe_map(x, y, g1, g2, npix=500, nbin=NBIN, transpose=False, sigma_px=None):
    """Map recipe (dimensionless shape, no x50 * Sigma_crit): histogram2d(x,y, nbin) mean gamma per cell
    (empty -> 0; counts+1e-6) -> mean-subtracted FFT KS -> bilinear nbin->npix -> gaussian_filter(sigma).
    Returned orientation: transpose=False -> image[row=y, col=x] (the net effect of the notebook's two transposes:
    histogram2d(x,y) gives [ix,iy]; meshgrid(y_new,x_new) in the notebook transposes it back);
    transpose=True -> [x, y] (no final transposition)."""
    G1, xe, ye = np.histogram2d(x, y, bins=nbin, weights=g1)
    G2, _, _ = np.histogram2d(x, y, bins=nbin, weights=g2)
    cnt, _, _ = np.histogram2d(x, y, bins=nbin)
    k = _ks_recipe(G1 / (cnt + 1e-6), G2 / (cnt + 1e-6))
    B = interp_matrix(nbin, npix)
    m = B @ k @ B.T                                   # [ix, iy] grid, linear (bilinear) interpolation
    m = gaussian_filter(m, recipe_sigma_px(npix) if sigma_px is None else sigma_px)
    return m if transpose else m.T


def masked_acf_radial(num, den, maxlag):
    """radial profile from linear-lag numerator/denominator arrays (fft layout). returns xi(lag px) normalised xi(0)=1."""
    n = num.shape[0]
    f = np.fft.fftfreq(n) * n
    r = np.rint(np.hypot(f[:, None], f[None, :])).astype(int)
    ok = r <= maxlag
    sn = np.bincount(r[ok], weights=num[ok], minlength=maxlag + 1)
    sd = np.bincount(r[ok], weights=den[ok], minlength=maxlag + 1)
    xi = sn / np.maximum(sd, 1e-9)
    return xi / xi[0]


def acf_halfwidth(xi, pix_arcsec):
    """lag [arcsec] where xi first drops below 0.5 (linear interpolation)."""
    i = np.argmax(xi < 0.5)
    if i == 0:
        return np.nan
    return (i - 1 + (xi[i - 1] - 0.5) / (xi[i - 1] - xi[i])) * pix_arcsec


def _fit_mask(npix, pix_arcsec):
    nb = int(np.ceil(60.0 / pix_arcsec)); m = np.zeros((npix, npix), bool); m[nb:npix - nb, nb:npix - nb] = True
    return m


def _acf_terms(f, m, N):
    """numerator and denominator of the masked autocorrelation (zero-padded FFT)."""
    f = np.where(m, f - f[m].mean(), 0.0); w = m.astype(float)
    F = np.fft.rfft2(f, (N, N)); W = np.fft.rfft2(w, (N, N))
    return np.fft.irfft2(np.abs(F) ** 2, (N, N)), np.fft.irfft2(np.abs(W) ** 2, (N, N))


def empirical_noise(data, row, peak_rc, rmin_arcmin=4.0, maxlag=80):
    """Off-cluster pixels (beyond rmin of the peak, outside 1' border, |d| >= 1e-6 max) -> robust sigma (MAD),
    ACF half-width (arcsec), xi(lag). peak_rc = (row, col) of the map peak."""
    n = data.shape[0]; pa = row['pix_arcsec']
    yy, xx = np.indices(data.shape)
    rad = np.hypot(yy - peak_rc[0], xx - peak_rc[1]) * pa / 60.0
    nz = np.abs(data) >= 1e-6 * np.abs(data).max()
    m = _fit_mask(n, pa) & (rad > rmin_arcmin) & nz
    v = data[m]; med = np.median(v); sig = 1.4826 * np.median(np.abs(v - med))
    num, den = _acf_terms(data, m, 2 * n)
    xi = masked_acf_radial(num, den, maxlag)
    return dict(sigma=float(sig), xi=xi, halfwidth_arcsec=acf_halfwidth(xi, pa), n_pix=int(m.sum()),
                zero_frac=float(1 - nz.mean()))


def raw_positions(row):
    """background galaxies of one of the 9 raw clusters: (x, y, e1, e2) in image px (map recipe uses x,y columns);
    same selection as run_mc (matched, z_peak>z_l+0.1, subsampled to n_bg of significance_summary)."""
    key = config._norm(row['name']); sm = _raw_clusters().loc[key]
    g = pd.read_csv(RAW / f"galaxies_{sm.cluster}.csv", usecols=['x', 'y', 'e1', 'e2', 'matched', 'z_peak'])
    sn = pd.read_csv(RAW / 'significance_summary.csv'); sn['key'] = sn.cluster.map(config._norm)
    nbg = int(sn.set_index('key').loc[key].n_bg)
    bg = g[g.matched & (g.z_peak > row['z'] + 0.1)]
    if len(bg) >= nbg:
        bg = bg.iloc[np.sort(np.random.default_rng(0).choice(len(bg), nbg, replace=False))]
    return bg.x.values, bg.y.values, bg.e1.values, bg.e2.values


def recipe_noise_mc(row, n_real=100, seed=0, sigma_e=0.26, n_gal=None, save=True):
    """Recipe noise MC. Raw clusters: random rotation of the real e1,e2 at the real x,y. Others: uniform random positions
    (N = n_gal * fov^2) with Gaussian e (sigma_e per component). Returns xi(lag px), rel. sigma map, sigma of the noise map."""
    rng = np.random.default_rng(seed); n = int(row['npix']); pa = row['pix_arcsec']
    raw = config._norm(row['name']) in set(_raw_clusters().index)
    if raw:
        x, y, e1, e2 = raw_positions(row)
    else:
        if n_gal is None:
            n_gal = float(build_noise_table().set_index('cluster').loc[row['name']].n_gal)
        N = int(round(n_gal * row['fov_arcmin'] ** 2))
    m = _fit_mask(n, pa); N2 = 2 * n
    s1 = np.zeros((n, n)); s2 = np.zeros((n, n)); num = np.zeros((N2, N2)); den = np.zeros((N2, N2))
    for _ in range(n_real):
        if raw:
            a = rng.uniform(0, 2 * np.pi, len(x)); c, s = np.cos(2 * a), np.sin(2 * a)
            mp = recipe_map(x, y, e1 * c - e2 * s, e1 * s + e2 * c, n)
        else:
            xx, yy = rng.uniform(0, 1, N), rng.uniform(0, 1, N)
            mp = recipe_map(xx, yy, rng.normal(0, sigma_e, N), rng.normal(0, sigma_e, N), n)
        s1 += mp; s2 += mp * mp
        a_, b_ = _acf_terms(mp, m, N2); num += a_; den += b_
    sd = np.sqrt(np.maximum(s2 / n_real - (s1 / n_real) ** 2, 0))
    xi = masked_acf_radial(num / n_real, den / n_real, 80)
    sig_med = float(np.median(sd[m]))
    out = dict(xi=xi, lag_px=np.arange(81), sigma_rel=(sd / sig_med).astype(np.float32), sigma_noise_med=sig_med,
               halfwidth_arcsec=acf_halfwidth(xi, pa), raw=raw)
    if save:
        np.savez(RECIPE_DIR / f"recipe_{row['name']}.npz", r_mpc=out['lag_px'] * row['pix_mpc'],
                 r_arcsec=out['lag_px'] * pa, **{k: out[k] for k in ('xi', 'lag_px', 'sigma_rel', 'sigma_noise_med',
                                                                      'halfwidth_arcsec', 'raw')})
    return out


def _recipe_job(row):
    t0 = time.time() if 'time' in globals() else 0
    data = config.load_map(row)
    meta = pd.read_csv(config.OUT_DIR / 'maps_metadata.csv').set_index('name').loc[row['name']]
    emp = empirical_noise(data, row, (meta['peak_y'], meta['peak_x']))
    mc = recipe_noise_mc(row)
    return dict(cluster=row['name'], source='raw_rotation' if mc['raw'] else 'random_positions', npix=row['npix'],
                z=row['z'], sigma_emp=emp['sigma'], zero_frac=emp['zero_frac'], hw_mc_arcsec=mc['halfwidth_arcsec'],
                hw_real_arcsec=emp['halfwidth_arcsec'], hw_ratio=mc['halfwidth_arcsec'] / emp['halfwidth_arcsec'],
                sigma_noise_mc_dimless=mc['sigma_noise_med'], n_offcluster_pix=emp['n_pix'])


def build_recipe_table(n_jobs=18, force=False):
    f = NOISE_DIR / 'recipe_noise_table.csv'
    if f.exists() and not force:
        return pd.read_csv(f)
    from joblib import Parallel, delayed
    t = config.build_cluster_table()
    rows = Parallel(n_jobs=n_jobs)(delayed(_recipe_job)(r.to_dict()) for _, r in t.iterrows())
    df = pd.DataFrame(rows); df.to_csv(f, index=False)
    return df


def recipe_xi_sigma(row):
    """-> (r_mpc, xi, sigma_rel map or None) of the recipe noise for a cluster."""
    d = np.load(RECIPE_DIR / f"recipe_{row['name']}.npz")
    return d['r_mpc'], d['xi'], (d['sigma_rel'] if bool(d['raw']) else None)
