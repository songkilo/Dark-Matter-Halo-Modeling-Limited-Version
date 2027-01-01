"""Generic fitter: 5 DM profile models x ablation rungs 0-4, DE -> least_squares -> dynesty.
Units Mpc, Msun.  Rungs: 0 white diag sigma(MAD), full-res, kappa0=0, centre fixed, q=1;
1 +free kappa0; 2 decimated grid + full correlated covariance (noise.py); 3 +LSS (TODO hook, == 2);
4 +free centre, q, phi.  Optional f_int (diagonal approximation) via opts['fint']."""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import sys, time, argparse, zlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import optimize
from scipy.linalg import solve_triangular
import dynesty

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
import config, forward, noise
from profiles import MODELS, Beta, derive, from_M200_c, rho_crit

FIT_DIR = config.OUT_DIR / 'fits'
ARCMIN = 1.0   # +-1 arcmin centre prior converted to Mpc per cluster
VARIANTS = ('nfw', 'gnfw', 'einasto', 'burkert', 'beta', 'beta1')   # 'gnfw_outer': TODO (not implemented)
DEFAULT_OPTS = dict(fint=False, sigma_mode='shape',
                    nlive=300, dlogz=0.1, de_maxiter=200, de_popsize=15, bound_frac=0.05)


# ------------------------------------------------------------------ parameterisation
def model_params(variant):
    """list of (name, lo, hi) for the physical part."""
    if variant == 'beta':
        return [('logM200', 13, 16), ('log10_rc', -2, 0), ('beta', 0.35, 2)]
    if variant == 'beta1':
        return [('logM200', 13, 16), ('log10_rc', -2, 0)]
    p = [('logM200', 13, 16), ('log10_c', 0, 1.3)]
    return p + {'gnfw': [('gamma', 0, 1.9)], 'einasto': [('alpha', 0.05, 0.6)]}.get(variant, [])


def nuisance_params(rung, sig_peak, ang_mpc):
    p = []
    if rung >= 1:
        p.append(('kappa0', -0.5 * sig_peak, 0.5 * sig_peak))
    if rung >= 4:
        p += [('dx0', -ang_mpc, ang_mpc), ('dy0', -ang_mpc, ang_mpc), ('q', 0.4, 1.0), ('phi', 0.0, np.pi)]
    return p


def beta_native(logM, log10_rc, b, z):
    """(rho0, r_c, beta) with M200 fixed (closed form: rho0 = M200/(4 pi rc^3 mt(r200/rc))); None if r_c>0.5 r200."""
    r200 = (3 * 10 ** logM / (4 * np.pi * 200 * rho_crit(z))) ** (1 / 3)
    rc = 10 ** log10_rc
    if rc > 0.5 * r200:
        return None
    return (10 ** logM / (4 * np.pi * rc ** 3 * Beta.mt(r200 / rc, b)), rc, b)


def native(variant, th, z):
    """physical params -> native (rho_s, r_s[, shape]) or None if rejected."""
    if variant == 'beta':
        return beta_native(th[0], th[1], th[2], z)
    if variant == 'beta1':
        return beta_native(th[0], th[1], 1.0, z)
    m = MODELS[variant]
    shape = th[2] if len(th) > 2 else None
    return from_M200_c(m, th[0], 10 ** th[1], shape, z)


class _Fast:
    """Wraps (model,p) so forward.model_map gets sigma(R) from a 1-D log-log table (speed)."""
    def __init__(self, model, rmin, rmax):
        self.model, self.lr = model, np.linspace(np.log(rmin), np.log(rmax), 500)
    def sigma(self, R, p):
        s = self.model.sigma(np.exp(self.lr), p)
        return np.exp(np.interp(np.log(R), self.lr, np.log(np.maximum(s, 1e-300))))


# ------------------------------------------------------------------ problem set-up
class Problem:
    def __init__(self, row, variant, rung, opts=None, data=None, centre_xy=None, sig_peak=None):
        o = dict(DEFAULT_OPTS); o.update(opts or {}); self.o = o
        self.row, self.variant, self.rung, self.z = row, variant, rung, row['z']
        self.model = Beta if variant.startswith('beta') else MODELS[variant]
        g = forward.make_grid(row)
        if data is not None:
            g['data'] = data
        self.grid, fwhm_pix, pix = g, g['fwhm_pix'], g['pix_mpc']
        n = g['data'].shape[0]
        meta = pd.read_csv(config.OUT_DIR / 'maps_metadata.csv').set_index('name').loc[row['name']]
        if centre_xy is None:
            if data is None:
                px, py = meta['peak_x'], meta['peak_y']
            else:   # mock: smoothed peak of the data inside the fit mask
                iy, ix = np.unravel_index(np.argmax(np.where(g['mask'], data, -np.inf)), data.shape)
                px, py = ix, iy
            centre_xy = ((px - (n - 1) / 2) * pix, (py - (n - 1) / 2) * pix)
        self.cx, self.cy = centre_xy
        self.sig_peak = float(sig_peak if sig_peak is not None else (meta['sigma_peak'] if data is None
                                                                      else data[g['mask']].max()))
        ang_mpc = np.radians(1 / 60) * config.COSMO.angular_diameter_distance(row['z']).value
        self.mp = model_params(variant)
        self.nu = nuisance_params(rung, self.sig_peak, ang_mpc)
        self.pars = self.mp + self.nu
        self.names = [p[0] for p in self.pars]
        self.lo = np.array([p[1] for p in self.pars]); self.hi = np.array([p[2] for p in self.pars])
        self.k = len(self.pars)
        self.nm = len(self.mp)
        self.fint = bool(o['fint'])
        if self.fint:
            self.k += 1; self.lo = np.append(self.lo, -6.0); self.hi = np.append(self.hi, 0.0)
            self.names.append('ln_fint')
        self.rmin, self.rmax = 0.25 * pix, 3.0 * n * pix
        self.fast = _Fast(self.model, self.rmin, self.rmax)
        d, m = g['data'], g['mask']
        if rung <= 1:
            self.sel = m
            self.sigma = self._mad_sigma(d, m)
            self.step = 1
        else:
            step = max(1, int(round(fwhm_pix / 2))); self.step = step
            sel = np.zeros_like(m); sel[::step, ::step] = m[::step, ::step]
            self.sel = sel
            self.sigma = (self._mad_sigma(d, m) if o['sigma_mode'] == 'mad' else noise.sigma_for(row)[0])
        self.N = int(self.sel.sum())
        self.d = d[self.sel]
        self.Neff = self.N * (self.step ** 2) / (1.133 * fwhm_pix ** 2) if rung >= 2 else float(self.N)
        self.Neff_formula = self.N * (self.step ** 2) / (1.133 * fwhm_pix ** 2)
        self.w = self.Neff / self.N
        self.L = None
        if rung >= 2 and not self.fint:
            pts = np.c_[g['x'][self.sel], g['y'][self.sel]]
            C = noise.noise_cov(pts, self.sigma, noise.xi_for(row))   # rung 3: LSS hook inside noise_cov (zero)
            dg = np.diag(C).copy()
            self.L = None; self.jitter = 0.0
            for jit in (0, 1e-6, 1e-5, 1e-4, 1e-3):   # escalate jitter until positive definite (Gaussian kernel is ill-conditioned)
                try:
                    self.L = np.linalg.cholesky(C + jit * np.diag(dg)); self.jitter = jit; break
                except np.linalg.LinAlgError:
                    continue
            if self.L is not None:
                self.logdet = 2 * np.log(np.diag(self.L)).sum()
            else:   # fallback: eigen-decomposition with eigenvalue floor; whitening matrix Winv = Lam^-1/2 Q^T
                lam, Q = np.linalg.eigh(C); lam = np.maximum(lam, 1e-6 * lam.max()); self.jitter = -1.0
                self.Winv = Q.T / np.sqrt(lam)[:, None]; self.logdet = np.log(lam).sum()
                self.L = 'eig'
        self.base_x0 = np.zeros(self.k); self.mid = 0.5 * (self.lo + self.hi)

    def _mad_sigma(self, d, m):
        """1.4826 MAD (3 sigma clipped) of the outer 25% (radius from map centre) of the fit region."""
        r = np.hypot(self.grid['x'], self.grid['y'])[m]
        v = d[m][r > np.quantile(r, 0.75)]
        for _ in range(5):
            med = np.median(v); s = 1.4826 * np.median(np.abs(v - med)); v = v[np.abs(v - med) < 3 * s]
        return s

    # ---- model
    def unpack(self, th):
        mp = th[:self.nm]; i = self.nm
        k0 = th[i] if self.rung >= 1 else 0.0
        if self.rung >= 4:
            dx, dy, q, phi = th[i + 1:i + 5]
        else:
            dx = dy = phi = 0.0; q = 1.0
        return mp, k0, dx, dy, q, phi

    def model_vals(self, th):
        mp, k0, dx, dy, q, phi = self.unpack(th)
        p = native(self.variant, mp, self.z)
        if p is None:
            return None
        m = forward.model_map(self.fast, p, self.cx + dx, self.cy + dy, q, phi, k0, self.grid,
                              self.grid['fwhm_mpc'])
        return m[self.sel]

    def _white(self, r):
        if isinstance(self.L, str):
            return self.Winv @ r
        return solve_triangular(self.L, r, lower=True, check_finite=False)

    def logl(self, th):
        m = self.model_vals(th)
        if m is None or not np.all(np.isfinite(m)):
            return -np.inf
        r = self.d - m
        if self.L is not None:
            z = self._white(r)
            return -0.5 * (z @ z + self.logdet + self.N * np.log(2 * np.pi))
        if self.fint:
            s2 = self.sigma ** 2 / self.w + (np.exp(th[-1]) * m) ** 2
        else:
            s2 = self.sigma ** 2
        return -0.5 * np.sum(r * r / s2 + np.log(2 * np.pi * s2)) * (1.0 if self.rung <= 1 or self.fint else 1.0)

    def whitened(self, th):
        m = self.model_vals(th)
        if m is None or not np.all(np.isfinite(m)):
            return np.full(self.N, 1e6)
        r = self.d - m
        if self.L is not None:
            return self._white(r)
        s = np.sqrt(self.sigma ** 2 / self.w + (np.exp(th[-1]) * m) ** 2) if self.fint else self.sigma
        return r / s

    def ptform(self, u):
        return self.lo + u * (self.hi - self.lo)


# ------------------------------------------------------------------ fit
def _seed(*a):
    return zlib.crc32('|'.join(map(str, a)).encode()) % (2 ** 31)


def fit_one(row, variant, rung, opts=None, data=None, centre_xy=None, sig_peak=None, tag=None, save=True,
            seed=None, out_dir=None):
    t0 = time.time()
    pr = Problem(row, variant, rung, opts, data, centre_xy, sig_peak)
    o = pr.o
    seed = _seed(row['name'], variant, rung, tag) if seed is None else seed
    rng = np.random.default_rng(seed)
    nll = lambda th: min(1e30, -pr.logl(th)) if np.isfinite(pr.logl(th)) else 1e30
    de = optimize.differential_evolution(nll, list(zip(pr.lo, pr.hi)), popsize=o['de_popsize'],
                                         maxiter=o['de_maxiter'], polish=False, seed=seed, tol=1e-6)
    ls = optimize.least_squares(pr.whitened, de.x, bounds=(pr.lo, pr.hi), x_scale=(pr.hi - pr.lo))
    best = ls.x if pr.logl(ls.x) > pr.logl(de.x) else de.x
    best_ll = pr.logl(best)
    sam = dynesty.NestedSampler(pr.logl, pr.ptform, pr.k, nlive=o['nlive'], bound='multi', sample='rwalk',
                                rstate=rng, periodic=[pr.names.index('phi')] if 'phi' in pr.names else None)
    sam.run_nested(dlogz=o['dlogz'], print_progress=False)
    res = sam.results
    samples = res.samples
    w = np.exp(res.logwt - res.logz[-1]); w /= w.sum()
    idx = rng.choice(len(w), 2000, p=w)
    rs = samples[idx]
    maxll = max(best_ll, float(res.logl.max()))
    # derived
    der = []
    for th in rs:
        p = native(pr.variant, th[:pr.nm], pr.z)
        d = derive(pr.model, p, pr.z)
        d.update(rho_s=p[0], r_s=p[1])
        der.append(d)
    der = pd.DataFrame(der)
    # statistics
    k = pr.k
    Nic = pr.Neff if rung >= 2 else pr.N
    aic = 2 * k - 2 * maxll
    aicc = aic + 2 * k * (k + 1) / (Nic - k - 1) if Nic - k - 1 > 0 else np.nan
    bic = k * np.log(Nic) - 2 * maxll
    r = pr.whitened(best)
    chi2red = float(r @ r) / max(Nic - k, 1) * (pr.w if (rung < 2 or pr.fint) and False else 1.0)
    chi2 = float(r @ r)
    if rung >= 2:
        chi2red = chi2 / max(pr.Neff - k, 1)
    else:
        chi2red = chi2 / max(pr.N - k, 1)
    row_out = dict(cluster=row['name'], model=variant, rung=rung, logZ=res.logz[-1], logZerr=res.logzerr[-1],
                   maxlogL=maxll, k=k, N_fit=pr.N, N_eff=pr.Neff_formula, AIC=aic, AICc=aicc, BIC=bic,
                   chi2_red=chi2red, sigma_pix=pr.sigma, sigma_crit_choice=noise.sigma_for(row)[1])
    flags, rng_ = [], pr.hi - pr.lo
    for j, n in enumerate(pr.names):
        q = np.percentile(rs[:, j], [16, 50, 84])
        row_out.update({f'{n}_med': q[1], f'{n}_lo': q[0], f'{n}_hi': q[2], f'{n}_best': best[j]})
        if n != 'phi':
            fl = np.mean(rs[:, j] < pr.lo[j] + o['bound_frac'] * rng_[j]) > 0.3
            fh = np.mean(rs[:, j] > pr.hi[j] - o['bound_frac'] * rng_[j]) > 0.3
            if fl or fh:
                flags.append(f"{n}:{'lo' if fl else 'hi'}")
    for c in der.columns:
        q = np.nanpercentile(der[c], [16, 50, 84]) if np.isfinite(der[c]).any() else [np.nan] * 3
        row_out.update({f'{c}_med': q[1], f'{c}_lo': q[0], f'{c}_hi': q[2]})
    row_out['at_bound'] = ';'.join(flags)
    if variant == 'beta':
        row_out['beta_lt_2over3_frac'] = float(np.mean(rs[:, pr.names.index('beta')] < 2 / 3))
    elif variant == 'beta1':
        row_out['beta_lt_2over3_frac'] = 0.0
    C = np.corrcoef(rs.T) if k > 1 else np.eye(1)
    np.fill_diagonal(C, 0)
    if k > 1:
        i, j = np.unravel_index(np.argmax(np.abs(C)), C.shape)
        row_out['max_corr'] = float(abs(C[i, j])); row_out['max_corr_pair'] = f'{pr.names[i]}~{pr.names[j]}'
    row_out['ncall'] = int(res.ncall.sum())
    row_out['runtime_s'] = time.time() - t0
    if save:
        od = (out_dir or FIT_DIR / str(rung)); od.mkdir(parents=True, exist_ok=True)
        np.savez(od / f"{row['name']}__{variant}{('__' + tag) if tag else ''}.npz", samples=samples, weights=w,
                 logl=res.logl, logz=res.logz[-1], logzerr=res.logzerr[-1], maxlogl=maxll, best=best,
                 names=np.array(pr.names), resampled=rs, derived=der.to_numpy(), derived_names=np.array(der.columns),
                 k=k, N_fit=pr.N, N_eff=pr.Neff_formula)
    return row_out


def _job(a):
    row, variant, rung, opts = a
    try:
        return fit_one(row.to_dict() if hasattr(row, 'to_dict') else row, variant, rung, opts)
    except Exception as e:   # keep batch alive
        import traceback; traceback.print_exc()
        return dict(cluster=row['name'], model=variant, rung=rung, error=repr(e))


def update_summary(rows, rung):
    f = FIT_DIR / str(rung) / 'summary.csv'; f.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(rows)
    if f.exists():
        old = pd.read_csv(f)
        key = set(zip(new.cluster, new.model))
        old = old[[(c, m) not in key for c, m in zip(old.cluster, old.model)]]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(f, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--clusters', required=True); ap.add_argument('--models', default='nfw,gnfw,einasto,burkert,beta')
    ap.add_argument('--rung', type=int, default=4); ap.add_argument('--njobs', type=int, default=18)
    ap.add_argument('--nlive', type=int, default=300); ap.add_argument('--fint', action='store_true')
    a = ap.parse_args()
    from joblib import Parallel, delayed
    t = config.build_cluster_table()
    names = list(t.name) if a.clusters == 'all' else [c.strip() for c in a.clusters.split(',')]
    opts = dict(nlive=a.nlive, fint=a.fint)
    jobs = [(t[t.name == n].iloc[0], m, a.rung, opts) for n in names for m in a.models.split(',')]
    rows = Parallel(n_jobs=a.njobs)(delayed(_job)(j) for j in jobs)
    good = [r for r in rows if 'error' not in r]
    if good:
        update_summary(good, a.rung)
    show = ['cluster', 'model', 'logZ', 'logZerr', 'maxlogL', 'k', 'at_bound', 'runtime_s']
    print(pd.DataFrame(good)[show].round(2).to_string(index=False) if good else 'no successful fits')
    for r in rows:
        if 'error' in r:
            print('ERR', r)


if __name__ == '__main__':
    main()


# =====================================================================================================
# FAST AMPLITUDE-FREE FIT (recipe maps).  theta = (log10 A, log10 r_scale [Mpc], shape?, kappa0?, dx, dy, q, phi)
#   A = Sigma at R = r_scale in map units (free). Rungs: 0 white, no k0, fixed centre, q=1 | 1 +k0 (white) |
#   2 correlated covariance xi(r)*sigma (recipe MC, +k0) | 3 == 2 (LSS TODO) | 4 +free centre, q, phi.
# =====================================================================================================
from scipy.linalg import solve_triangular as _stri
from scipy.ndimage import gaussian_filter as _gf
from profiles import Burkert, NFW, GNFW, Einasto

FAST_MODELS = ('nfw', 'gnfw', 'beta', 'einasto', 'burkert')
FAST_CLS = {'nfw': NFW, 'gnfw': GNFW, 'beta': Beta, 'einasto': Einasto, 'burkert': Burkert}
SHAPE = {'gnfw': ('gamma', 0.0, 2.0), 'beta': ('beta', 0.35, 2.0), 'einasto': ('alpha', 0.05, 0.6)}
RFIT_ARCMIN = 5.0


def r_m2_factor(variant, shape):
    """r_-2 / r_scale (nan if undefined)."""
    if variant == 'gnfw': return 2 - shape
    if variant == 'beta': return np.sqrt(2 / (3 * shape - 2)) if shape > 2 / 3 else np.nan
    if variant == 'burkert': return float(Burkert.k())
    return 1.0


class FastProblem:
    def __init__(self, row, variant, rung, data=None, opts=None, zero_mask=None, rfit_arcmin=RFIT_ARCMIN):
        self.row, self.variant, self.rung, self.z = row, variant, rung, row['z']
        self.model = FAST_CLS[variant]
        n = int(row['npix']); pa = row['pix_arcsec']; pix = row['pix_mpc']
        d = config.load_map(row) if data is None else np.asarray(data, float)
        nz = np.abs(d) >= 1e-6 * np.abs(d).max()
        if zero_mask is not None:
            nz &= zero_mask
        inner = noise._fit_mask(n, pa)
        iy, ix = np.unravel_index(np.argmax(np.where(inner & nz, d, -np.inf)), d.shape)
        self.peak_rc = (iy, ix)
        emp = noise.empirical_noise(np.where(nz, d, 0.0), row, (iy, ix))
        self.sigma_emp = emp['sigma']; self.zero_frac = emp['zero_frac']; self.hw_emp = emp['halfwidth_arcsec']
        # fit points: cell-centre lattice, within rfit of the peak, interior, non-zero
        lat = np.rint(np.arange(noise.NBIN) * (n - 1) / (noise.NBIN - 1)).astype(int)
        L = np.zeros((n, n), bool); L[np.ix_(lat, lat)] = True
        yy, xx = np.indices(d.shape)
        rad = np.hypot(yy - iy, xx - ix) * pa / 60.0
        self.sel = L & inner & nz & (rad < rfit_arcmin)
        if config._norm(row['name']) in set(noise._raw_clusters().index):      # known galaxy positions -> occupancy mask
            xg, yg = noise.raw_positions(row)[:2]
            self.tf = forward.MaskedTransfer(n, pix, self.sel, np.histogram2d(xg, yg, bins=noise.NBIN)[0] > 0)
        else:
            self.tf = forward.Transfer(n, pix, self.sel)
        self.d = d[self.sel]; self.N = int(self.sel.sum())
        c0 = (n - 1) / 2
        self.pts = np.c_[(xx[self.sel] - c0) * pix, (yy[self.sel] - c0) * pix]
        self.cx, self.cy = (ix - c0) * pix, (iy - c0) * pix
        ang = np.radians(1 / 60) * config.COSMO.angular_diameter_distance(row['z']).value
        peak = float(d[inner & nz].max())
        self.sigma_i = np.full(self.N, self.sigma_emp)
        r_mpc, xi, srel = noise.recipe_xi_sigma(row)
        if srel is not None:
            self.sigma_i = self.sigma_emp * srel[self.sel].astype(float)
        pars = [('logA', np.log10(0.1 * self.sigma_emp), np.log10(100 * peak)), ('log_rs', np.log10(0.02), np.log10(3.0))]
        if variant in SHAPE: pars.append(SHAPE[variant])
        if rung >= 1: pars.append(('kappa0', -0.5 * peak, 0.5 * peak))
        if rung >= 4: pars += [('dx0', -ang, ang), ('dy0', -ang, ang), ('q', 0.3, 1.0), ('phi', 0.0, np.pi)]
        self.names = [p[0] for p in pars]; self.lo = np.array([p[1] for p in pars]); self.hi = np.array([p[2] for p in pars])
        self.k = len(pars); self.i_shape = 2 if variant in SHAPE else None
        self.L = None
        if rung >= 2:
            r = np.sqrt(((self.pts[:, None] - self.pts[None]) ** 2).sum(-1))
            K = np.interp(r, r_mpc, xi, right=0.0)
            C = K * self.sigma_i[:, None] * self.sigma_i[None]
            dg = np.diag(C).copy(); self.jitter = 0.0
            for jit in (1e-2, 3e-2, 1e-1):   # 1% of variance white floor = transfer-function systematics (~10% of sigma)
                try:
                    self.L = np.linalg.cholesky(C + jit * np.diag(dg)); self.jitter = jit; break
                except np.linalg.LinAlgError:
                    continue
            if self.L is None:
                lam, Q = np.linalg.eigh(C); lam = np.maximum(lam, 1e-6 * lam.max())
                self.L = np.linalg.cholesky((Q * lam) @ Q.T); self.jitter = -1.0
            self.logdet = 2 * np.log(np.diag(self.L)).sum()
            self.Winv = np.ascontiguousarray(_stri(self.L, np.eye(self.N), lower=True)).astype(np.float32)
        else:
            self.logdet = 2 * np.log(self.sigma_i).sum()

    def unpack(self, th):
        i = 2 + (self.i_shape is not None)
        shape = th[2] if self.i_shape is not None else None
        k0 = th[i] if self.rung >= 1 else 0.0
        if self.rung >= 4: dx, dy, q, phi = th[i + 1:i + 5]
        else: dx = dy = phi = 0.0; q = 1.0
        return 10 ** th[0], 10 ** th[1], shape, k0, dx, dy, q, phi

    def model_vals(self, th):
        A, rs, shape, k0, dx, dy, q, phi = self.unpack(th)
        f = forward.unit_profile(self.model, rs, shape)
        c = self.tf.cell_values(lambda R: A * f(R), self.cx + dx, self.cy + dy, q, phi)
        return self.tf.apply(c) + k0

    def whitened(self, th):
        m = self.model_vals(th)
        if not np.all(np.isfinite(m)): return np.full(self.N, 1e6)
        r = self.d - m
        return (self.Winv @ r.astype(np.float32)).astype(float) if self.rung >= 2 else r / self.sigma_i

    def logl(self, th):
        m = self.model_vals(th)
        if not np.all(np.isfinite(m)): return -np.inf
        r = self.d - m
        z = (self.Winv @ r.astype(np.float32)).astype(float) if self.rung >= 2 else r / self.sigma_i
        return -0.5 * (z @ z + self.logdet + self.N * np.log(2 * np.pi))

    def ptform(self, u): return self.lo + u * (self.hi - self.lo)


def fast_fit(row, variant, rung, data=None, zero_mask=None, nlive=150, dlogz=0.1, de_maxiter=120, seed=None,
             tag='', save_dir=None, truth=None, nres=2000, problem=None):
    t0 = time.time()
    pr = problem or FastProblem(row, variant, rung, data, zero_mask=zero_mask)
    seed = _seed(row['name'], variant, rung, tag) if seed is None else seed
    rng = np.random.default_rng(seed)
    nll = lambda th: -v if np.isfinite(v := pr.logl(th)) else 1e30
    de = optimize.differential_evolution(nll, list(zip(pr.lo, pr.hi)), popsize=12, maxiter=de_maxiter, polish=False,
                                         seed=seed, tol=1e-7)
    ls = optimize.least_squares(pr.whitened, de.x, bounds=(pr.lo, pr.hi), x_scale=(pr.hi - pr.lo))
    best = ls.x if pr.logl(ls.x) > pr.logl(de.x) else de.x
    maxll = pr.logl(best)
    out = dict(cluster=row['name'], model=variant, rung=rung, N_fit=pr.N, k=pr.k, maxlogL=maxll,
               BIC=pr.k * np.log(pr.N) - 2 * maxll, AIC=2 * pr.k - 2 * maxll, sigma_emp=pr.sigma_emp,
               jitter=getattr(pr, 'jitter', np.nan), chi2_red=float(np.sum(pr.whitened(best) ** 2) / max(pr.N - pr.k, 1)))
    for n_, b in zip(pr.names, best): out[f'{n_}_best'] = b
    out['log_rs_best_mpc'] = best[1]
    if rung in (0, 1):
        out['runtime_s'] = time.time() - t0
        return out
    sam = dynesty.NestedSampler(pr.logl, pr.ptform, pr.k, nlive=nlive, bound='multi', sample='rwalk', rstate=rng,
                                periodic=[pr.names.index('phi')] if 'phi' in pr.names else None)
    sam.run_nested(dlogz=dlogz, print_progress=False)
    res = sam.results
    w = np.exp(res.logwt - res.logz[-1]); w /= w.sum()
    rs = res.samples[rng.choice(len(w), nres, p=w)]
    out.update(logZ=res.logz[-1], logZerr=res.logzerr[-1], maxlogL=max(maxll, float(res.logl.max())), ncall=int(res.ncall.sum()))
    out['BIC'] = pr.k * np.log(pr.N) - 2 * out['maxlogL']
    flags = []
    for j, n_ in enumerate(pr.names):
        q_ = np.percentile(rs[:, j], [16, 50, 84]); out.update({f'{n_}_med': q_[1], f'{n_}_lo': q_[0], f'{n_}_hi': q_[2]})
        if n_ != 'phi':
            span = pr.hi[j] - pr.lo[j]
            fl, fh = np.mean(rs[:, j] < pr.lo[j] + 0.05 * span) > 0.3, np.mean(rs[:, j] > pr.hi[j] - 0.05 * span) > 0.3
            if fl or fh: flags.append(f"{n_}:{'lo' if fl else 'hi'}")
    out['at_bound'] = ';'.join(flags)
    sh = rs[:, 2] if pr.i_shape is not None else np.full(len(rs), np.nan)
    fac = np.array([r_m2_factor(variant, s) for s in sh]) if pr.i_shape is not None else np.full(len(rs), r_m2_factor(variant, None))
    lrm2 = rs[:, 1] + np.log10(fac)
    q_ = np.nanpercentile(lrm2, [16, 50, 84]) if np.isfinite(lrm2).any() else [np.nan] * 3
    out.update(log_rm2_lo=q_[0], log_rm2_med=q_[1], log_rm2_hi=q_[2])
    if variant == 'beta': out['beta_lt_2over3_frac'] = float(np.mean(sh < 2 / 3))
    if truth is not None:
        out['truth_log_rs'] = truth['log_rs']; out['cover_log_rs'] = bool(out['log_rs_lo'] <= truth['log_rs'] <= out['log_rs_hi'])
        out['bias_log_rs'] = out['log_rs_med'] - truth['log_rs']
        if truth.get('model') == variant and truth.get('shape') is not None and pr.i_shape is not None:
            sn = pr.names[2]; out['truth_shape'] = truth['shape']
            out['cover_shape'] = bool(out[f'{sn}_lo'] <= truth['shape'] <= out[f'{sn}_hi']); out['bias_shape'] = out[f'{sn}_med'] - truth['shape']
    out['runtime_s'] = time.time() - t0
    if save_dir is not None:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(Path(save_dir) / f"{row['name']}__{variant}{('__' + tag) if tag else ''}.npz", resampled=rs.astype(np.float32),
                            names=np.array(pr.names), logz=out['logZ'], maxlogl=out['maxlogL'])
    return out
