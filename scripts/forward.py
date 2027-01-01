"""Forward model: elliptical profile -> 60" Gaussian beam -> + kappa0. Units Mpc, Msun."""
import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config

FWHM2SIG = 1 / (2 * np.sqrt(2 * np.log(2)))


def make_grid(row):
    """Pixel coords (Mpc, rel. to map centre), data, and fit mask (1' border + constant-valued runs excluded)."""
    data = config.load_map(row)
    n, pix = data.shape[0], row['pix_mpc']
    c = (np.arange(n) - (n - 1) / 2) * pix
    x, y = np.meshgrid(c, c)            # x along columns, y along rows
    nb = int(np.ceil(60.0 / row['pix_arcsec']))
    mask = np.zeros((n, n), bool)
    mask[nb:n - nb, nb:n - nb] = True
    const = (maximum_filter(data, 5, mode='nearest') - minimum_filter(data, 5, mode='nearest')) == 0
    mask &= ~const
    return dict(x=x, y=y, data=data, mask=mask, pix_mpc=pix, fwhm_pix=row['fwhm_pix'],
                fwhm_mpc=row['fwhm_pix'] * pix)


def model_map(model, theta, x0, y0, q, phi, kappa0, grid, fwhm_mpc):
    dx, dy = grid['x'] - x0, grid['y'] - y0
    c, s = np.cos(phi), np.sin(phi)
    xp, yp = c * dx + s * dy, -s * dx + c * dy
    R = np.sqrt(q * xp * xp + yp * yp / q)
    R = np.maximum(R, 0.25 * grid['pix_mpc'])
    sig = model.sigma(R, theta)
    return gaussian_filter(sig, fwhm_mpc * FWHM2SIG / grid['pix_mpc'], mode='nearest') + kappa0


def decimate(arr, fwhm_pix):
    step = max(1, int(round(fwhm_pix / 2)))
    return arr[::step, ::step]


# =====================================================================================================
# FAST AMPLITUDE-FREE FORWARD MODEL for the map recipe maps
#   model Sigma -> mean over each 80x80 cell (3x3 sub-samples) -> bilinear 80->npix -> Gaussian sigma=8*npix/500 px
#   Both linear steps are separable (matrices Ty,Tx), so only the fit-region block of cells is evaluated and the
#   output is evaluated only at the decimated (cell-spaced) fit points.   ASSUMPTION: sigma scales with npix/500.
# =====================================================================================================
from scipy.ndimage import gaussian_filter1d
import noise as _noise

NSUB = 3
_LOGR = np.linspace(np.log(1e-3), np.log(40.0), 220)


class Transfer:
    def __init__(self, npix, pix_mpc, sel_rc, margin_cells=6, nbin=_noise.NBIN):
        """sel_rc: bool (npix,npix) fit-point mask; all True points must lie on the cell-centre lattice."""
        self.npix, self.pix, self.nbin = npix, pix_mpc, nbin
        B = _noise.interp_matrix(nbin, npix)
        T = gaussian_filter1d(B, _noise.recipe_sigma_px(npix), axis=0, mode='reflect')   # (npix, nbin)
        self.wc = (npix - 1) / (nbin - 1)                       # cell width in px
        pc = np.arange(nbin) * self.wc                          # cell-centre pixel coordinate
        iy, ix = np.nonzero(sel_rc)
        self.rows, self.cols = np.unique(iy), np.unique(ix)
        self.Ty, self.Tx = T[self.rows], T[self.cols]
        jy = np.nonzero(np.abs(self.Ty).max(0) > 1e-4)[0]; jx = np.nonzero(np.abs(self.Tx).max(0) > 1e-4)[0]
        self.jy = slice(jy[0], jy[-1] + 1); self.jx = slice(jx[0], jx[-1] + 1)
        self.Ty, self.Tx = self.Ty[:, self.jy], self.Tx[:, self.jx]
        off = (np.arange(NSUB) - (NSUB - 1) / 2) / NSUB * self.wc
        py = (pc[self.jy][:, None] + off[None, :]).ravel(); px = (pc[self.jx][:, None] + off[None, :]).ravel()
        c0 = (npix - 1) / 2
        PX, PY = np.meshgrid((px - c0) * pix_mpc, (py - c0) * pix_mpc)
        self.X, self.Y = PX, PY
        self.ncy, self.ncx = self.jy.stop - self.jy.start, self.jx.stop - self.jx.start
        self.pick = sel_rc[np.ix_(self.rows, self.cols)]
        self.n_eval = self.X.size

    def cell_values(self, sigfun, x0, y0, q, phi):
        dx, dy = self.X - x0, self.Y - y0
        c, s = np.cos(phi), np.sin(phi)
        xp, yp = c * dx + s * dy, -s * dx + c * dy
        R = np.sqrt(q * xp * xp + yp * yp / q)
        S = sigfun(np.maximum(R, 1e-3))
        return S.reshape(self.ncy, NSUB, self.ncx, NSUB).mean((1, 3))

    def apply(self, cvals):
        return (self.Ty @ cvals @ self.Tx.T)[self.pick]


def unit_profile(model, rs, shape):
    """sigma(R) normalised to 1 at R = r_scale, as a fast log-log interpolant."""
    X = np.exp(_LOGR) / rs
    s = model.sigma_t(X, shape)
    ls = np.log(np.maximum(s, 1e-300)) - np.log(float(model.sigma_t(np.array([1.0]), shape)[0]))
    return lambda R: np.exp(np.interp(np.log(R), _LOGR, ls))


class MaskedTransfer:
    """Transfer including the recipe's cell occupancy (raw-shape clusters, where the galaxy positions are known):
    cell-averaged model kappa (all 80x80 cells) -> padded-FFT shear -> x occupancy (empty cells = 0) -> mean-subtract ->
    periodic KS (no padding, as the recipe) -> bilinear + Gaussian at the fit points. Same interface as Transfer."""
    def __init__(self, npix, pix_mpc, sel_rc, occ_xy, nsub=2, nbin=_noise.NBIN):
        self.nbin, self.nsub = nbin, nsub
        B = _noise.interp_matrix(nbin, npix)
        T = gaussian_filter1d(B, _noise.recipe_sigma_px(npix), axis=0, mode='reflect')
        iy, ix = np.nonzero(sel_rc)
        self.rows, self.cols = np.unique(iy), np.unique(ix)
        self.Ty, self.Tx = T[self.rows], T[self.cols]
        self.pick = sel_rc[np.ix_(self.rows, self.cols)]
        wc = (npix - 1) / (nbin - 1); pc = np.arange(nbin) * wc
        off = (np.arange(nsub) - (nsub - 1) / 2) / nsub * wc
        p = (pc[:, None] + off[None, :]).ravel(); c0 = (npix - 1) / 2
        self.X, self.Y = np.meshgrid((p - c0) * pix_mpc, (p - c0) * pix_mpc)       # [iy_sub, ix_sub]
        self.occ = occ_xy.astype(float)                                              # [ix, iy]
        Np = 2 * nbin
        l1, l2 = np.meshgrid(np.fft.fftfreq(Np), np.fft.fftfreq(Np), indexing='ij')
        self.Dp = (l1 ** 2 - l2 ** 2 + 2j * l1 * l2) / (l1 ** 2 + l2 ** 2 + 1e-12)
        a, b = np.meshgrid(np.fft.fftfreq(nbin), np.fft.fftfreq(nbin), indexing='ij')
        self.Dc = np.conjugate((a ** 2 - b ** 2 + 2j * a * b) / (a ** 2 + b ** 2 + 1e-12))
        self.n_eval = self.X.size

    def cell_values(self, sigfun, x0, y0, q, phi):
        dx, dy = self.X - x0, self.Y - y0
        c, s = np.cos(phi), np.sin(phi)
        xp, yp = c * dx + s * dy, -s * dx + c * dy
        S = sigfun(np.maximum(np.sqrt(q * xp * xp + yp * yp / q), 1e-3))
        ns, nb = self.nsub, self.nbin
        return S.reshape(nb, ns, nb, ns).mean((1, 3)).T                              # [ix, iy]

    def apply(self, kxy):
        nb = self.nbin
        g = np.fft.ifft2(self.Dp * np.fft.fft2(kxy, (2 * nb, 2 * nb)))[:nb, :nb] * self.occ
        g = g - g.sum() / g.size                    # recipe: nanmean over all (incl. empty = 0) cells
        k = np.real(np.fft.ifft2(self.Dc * np.fft.fft2(g)))
        return (self.Ty @ k.T @ self.Tx.T)[self.pick]
