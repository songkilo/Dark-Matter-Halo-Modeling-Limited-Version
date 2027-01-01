"""Mock maps on real cluster grids. Units Mpc, Msun."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import config, forward, noise
from profiles import MODELS, Beta, from_M200_c, rho_crit

MOCK_DIR = config.OUT_DIR / 'mocks'
_cosmo_set = False


def duffy_c(logM, z):
    """c200 from colossus duffy08 (M in Msun/h)."""
    global _cosmo_set
    from colossus.cosmology import cosmology
    from colossus.halo import concentration
    if not _cosmo_set:
        cosmology.setCosmology('planck18'); _cosmo_set = True
    h = config.COSMO.h
    return float(concentration.concentration(10 ** logM * h, '200c', z, model='duffy08'))


def draw_truth(model, z, rng):
    """Truth dict {logM200, c_m2, shape}. c_m2 = r200/r_-2 of an NFW with the same M200 and Duffy c (0.15 dex scatter);
    Burkert/beta/Einasto/gNFW matched at M200 and r_m2 (beta-model: r_c = r_m2 sqrt((3b-2)/2))."""
    logM = rng.uniform(14.3, 15.3)
    c = 10 ** (np.log10(duffy_c(logM, z)) + rng.normal(0, 0.15))
    shape = {'einasto': rng.uniform(0.15, 0.3), 'beta': rng.uniform(0.8, 1.4), 'gnfw': rng.uniform(0.5, 1.5)}.get(model)
    return dict(logM200=logM, c_m2=c, shape=shape)


def make_mock(row, true_model, true_params, rng, pedestal_frac=0.0, gas_resid=0.0, sigma=None, seed_id=None):
    """Returns (mock map, truth dict, noise-free peak). true_params = dict(logM200, c_m2, shape)."""
    g = forward.make_grid(row)
    model = MODELS[true_model]
    p = from_M200_c(model, true_params['logM200'], true_params['c_m2'], true_params['shape'], row['z'])
    q, phi = rng.uniform(0.6, 1.0), rng.uniform(0, np.pi)
    fw = g['fwhm_mpc']
    m = forward.model_map(model, p, 0.0, 0.0, q, phi, 0.0, g, fw)
    peak = float(m[g['mask']].max())
    m = m + pedestal_frac * peak
    if gas_resid:
        tmpl = (1.0, 0.15, 0.7)           # beta=0.7, rc=0.15; rho0 = 1 -> scale to mass in 1 Mpc
        m1 = float(Beta.mass3d(1.0, tmpl))
        amp = gas_resid * 0.15 * float(model.mass3d(1.0, p))
        m = m + forward.model_map(Beta, (amp / m1, 0.15, 0.7), 0.0, 0.0, q, phi, 0.0, g, fw)
    sig = noise.sigma_for(row)[0] if sigma is None else sigma
    mock = m + noise.make_noise_realisation(m.shape, sig, g['fwhm_pix'], rng)
    truth = dict(model=true_model, q=q, phi=phi, pedestal_frac=pedestal_frac, gas_resid=gas_resid, sigma=sig,
                 cluster=row['name'], **{k: (None if v is None else float(v)) for k, v in true_params.items()})
    return mock, truth, peak


def save_mock(mid, mock, truth):
    MOCK_DIR.mkdir(parents=True, exist_ok=True)
    np.savez(MOCK_DIR / f'{mid}.npz', data=mock.astype(np.float32), truth=json.dumps(truth))


# =====================================================================================================
# RECIPE MOCKS: model gamma at galaxy positions (+ rotated real e / Gaussian e) -> recipe_map -> S/N-matched
# =====================================================================================================
from scipy.ndimage import map_coordinates
import forward as _fw

NG = 256


def galaxy_set(row, rng, sigma_e=0.26):
    """(x, y, e1, e2) : real background galaxies for the 9 raw clusters, else uniform random positions
    (N = n_gal fov^2) with Gaussian e (sigma_e per comp)."""
    if config._norm(row['name']) in set(noise._raw_clusters().index):
        return noise.raw_positions(row)
    n_gal = float(noise.build_noise_table().set_index('cluster').loc[row['name']].n_gal)
    N = int(round(n_gal * row['fov_arcmin'] ** 2))
    return rng.uniform(0, 1, N), rng.uniform(0, 1, N), rng.normal(0, sigma_e, N), rng.normal(0, sigma_e, N)


def plane_coords(x, y, npix, nbin=noise.NBIN):
    """galaxy position -> map-pixel plane coordinate of the cell it falls in (cell j sits at pixel j*(npix-1)/(nbin-1))."""
    wc = (npix - 1) / (nbin - 1)
    ux = (x - x.min()) / (x.max() - x.min()); uy = (y - y.min()) / (y.max() - y.min())
    return (ux * nbin - 0.5) * wc, (uy * nbin - 0.5) * wc


def shear_at(x, y, row, sigfun, x0, y0, q, phi):
    """gamma1,gamma2 (in units of the profile amplitude) of an elliptical model kappa=sigfun(R) [Mpc] at galaxy positions
    via padded FFT lensing on a NG^2 grid covering the recipe map plane. Index convention [ix, iy] (axis0 = x)."""
    n = int(row['npix']); pix = row['pix_mpc']; wc = (n - 1) / (noise.NBIN - 1)
    lo, hi = -wc, (n - 1) + wc
    pg = np.linspace(lo, hi, NG); c0 = (n - 1) / 2
    X, Y = np.meshgrid((pg - c0) * pix, (pg - c0) * pix, indexing='ij')
    dx, dy = X - x0, Y - y0; c, s = np.cos(phi), np.sin(phi)
    xp, yp = c * dx + s * dy, -s * dx + c * dy
    kap = sigfun(np.maximum(np.sqrt(q * xp * xp + yp * yp / q), 1e-3))
    Np = 2 * NG
    l1, l2 = np.meshgrid(np.fft.fftfreq(Np), np.fft.fftfreq(Np), indexing='ij')
    D = (l1 ** 2 - l2 ** 2 + 2j * l1 * l2) / (l1 ** 2 + l2 ** 2 + 1e-12)
    gam = np.fft.ifft2(D * np.fft.fft2(kap, (Np, Np)))[:NG, :NG]
    px, py = plane_coords(x, y, n)
    fx = (px - lo) / (hi - lo) * (NG - 1); fy = (py - lo) / (hi - lo) * (NG - 1)
    g1 = map_coordinates(gam.real, [fx, fy], order=1, mode='nearest'); g2 = map_coordinates(gam.imag, [fx, fy], order=1, mode='nearest')
    return g1, g2


def true_draw(true_model, rng):
    """true profile parameters. r_scale log-uniform; Einasto alpha=0.18, beta 0.55 or 1.0 for the two beta truths."""
    if true_model == 'nfw': return dict(model='nfw', variant='nfw', log_rs=rng.uniform(np.log10(0.2), np.log10(0.6)), shape=None)
    if true_model == 'einasto': return dict(model='einasto', variant='einasto', log_rs=rng.uniform(np.log10(0.2), np.log10(0.6)), shape=0.18)
    if true_model == 'burkert': return dict(model='burkert', variant='burkert', log_rs=rng.uniform(np.log10(0.15), np.log10(0.4)), shape=None)
    b = 0.55 if true_model == 'beta055' else 1.0
    return dict(model=true_model, variant='beta', log_rs=rng.uniform(np.log10(0.08), np.log10(0.4)), shape=b)


def recipe_mock(row, tr, rng, real_data, cache=None):
    """-> (mock map in real units, truth dict). S/N (peak / sigma_emp, peak = max in interior of non-zero pixels) matched to real map."""
    import fitter
    n = int(row['npix']); pa = row['pix_arcsec']
    x, y, e1, e2 = cache if cache is not None else galaxy_set(row, rng)
    q, phi = rng.uniform(0.6, 1.0), rng.uniform(0, np.pi)
    mod = fitter.FAST_CLS[tr['variant']]
    f = _fw.unit_profile(mod, 10 ** tr['log_rs'], tr['shape'])
    g1, g2 = shear_at(x, y, row, f, 0.0, 0.0, q, phi)
    sig_free = noise.recipe_map(x, y, g1, g2, n)
    a = rng.uniform(0, 2 * np.pi, len(x)); cc, ss = np.cos(2 * a), np.sin(2 * a)
    nmap = noise.recipe_map(x, y, e1 * cc - e2 * ss, e1 * ss + e2 * cc, n)
    inner = noise._fit_mask(n, pa)
    nz = np.abs(real_data) >= 1e-6 * np.abs(real_data).max()
    peak_real = float(real_data[inner & nz].max()); emp = noise.empirical_noise(np.where(nz, real_data, 0.0), row,
                                                      np.unravel_index(np.argmax(np.where(inner & nz, real_data, -np.inf)), real_data.shape))
    sn_real = peak_real / emp['sigma']
    sig_med = float(np.load(noise.RECIPE_DIR / f"recipe_{row['name']}.npz")['sigma_noise_med'])
    s = sn_real * sig_med / float(sig_free[inner].max())
    unit = emp['sigma'] / sig_med
    mock = (s * sig_free + nmap) * unit
    truth = dict(tr, q=q, phi=phi, sn_real=sn_real, amp_scale=s * unit, cluster=row['name'])
    return mock, truth, nz
