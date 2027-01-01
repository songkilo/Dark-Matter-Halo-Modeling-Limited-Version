"""Projected beta-model fit to Chandra 0.5-2 keV surface-brightness profiles (pure numpy/scipy/astropy/emcee).

Inputs (per obsid dir written by ciao_reduce.sh): 0.5-2_thresh.img (counts), 0.5-2_thresh.expmap (cm^2 s count/photon),
bkg.img (blank-sky counts), ptsrc.reg (wavdetect ellipses, physical coords), meta.txt.

Model (observed photon surface brightness, photon cm^-2 s^-1 arcsec^-2):
    S(R) = S0 (1 + R^2/rc^2)^(-3 beta + 1/2) + c
Counts expected in annulus i:  mu_i = sum_pix [S(R_pix)] * E_pix * Omega_pix + B_i     (Cash/Poisson likelihood)
with E the exposure map (cm^2 s), Omega the pixel solid angle (arcsec^2), B the scaled blank-sky counts.

S0 -> n_e0 (3D beta model n_e(r) = n_e0 (1 + r^2/rc^2)^(-3 beta/2); Cavaliere & Fusco-Femiano 1976, A&A 49, 137;
cf. Sarazin 1988 X-ray Emission from Clusters of Galaxies, ch. 5):
    int n_e n_H dl = (n_e0^2 / 1.2) sqrt(pi) rc Gamma(3 beta - 1/2)/Gamma(3 beta) (1 + R^2/rc^2)^(-3 beta + 1/2)
XSPEC APEC norm per sky area:  norm = 1e-14 Omega / (4 pi (1+z)^2) * int n_e n_H dl   [cm^-5; D_A cancels]
Observed photon flux = F1 * norm, F1 = absorbed 0.5-2 keV photon flux per unit norm (emissivity.py).
=> S0 = F1 * 1e-14 * Omega_as2 /(4 pi (1+z)^2) * n_e0^2/1.2 * sqrt(pi) rc_cm Gamma(3b-1/2)/Gamma(3b).
n_e/n_H = 1.2 (fully ionised, Z~0.3 Zsun); mu_e (~1.14-1.17) does not enter n_e0, only gas mass. rc_cm = rc_arcsec *
(pi/648000) * D_A(z; Planck18).
"""
from __future__ import annotations
import re, sys, json
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
from scipy import optimize, special
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
import config

ARCSEC = np.pi / 648000.0
KPC_CM = 3.0856775814913673e21
NE_NH = 1.2


# ------------------------------------------------------------------ physics
def geom_factor(beta):
    """sqrt(pi) Gamma(3b-1/2)/Gamma(3b): int (1+l^2)^(-3b) dl over (-inf,inf) in units of rc."""
    return np.sqrt(np.pi) * np.exp(special.gammaln(3 * beta - 0.5) - special.gammaln(3 * beta))


def da_kpc(z):
    return config.COSMO.angular_diameter_distance(z).to('kpc').value


def kpc_per_arcsec(z):
    return da_kpc(z) * ARCSEC


def s0_to_ne0(S0, rc_arcsec, beta, z, F1, ne_nh=NE_NH):
    """S0 [ph cm^-2 s^-1 arcsec^-2] -> n_e0 [cm^-3]. Vectorised over S0/rc/beta."""
    rc_cm = np.asarray(rc_arcsec) * kpc_per_arcsec(z) * KPC_CM
    pref = F1 * 1e-14 * 1.0 / (4 * np.pi * (1 + z) ** 2) * ARCSEC ** 2    # Omega = 1 arcsec^2 in sr
    return np.sqrt(np.asarray(S0) * ne_nh / (pref * rc_cm * geom_factor(np.asarray(beta))))


def ne0_to_s0(ne0, rc_arcsec, beta, z, F1, ne_nh=NE_NH):
    rc_cm = rc_arcsec * kpc_per_arcsec(z) * KPC_CM
    pref = F1 * 1e-14 / (4 * np.pi * (1 + z) ** 2) * ARCSEC ** 2
    return pref * ne0 ** 2 / ne_nh * rc_cm * geom_factor(beta)


_EM_CACHE = {}


def emissivity_lookup(cluster, z, kT, nh22):
    """F1(kT) for this cluster. Order: (1) outputs/xray/emissivity_grid.csv (made by make_response.sh in the CIAO env),
    (2) sherpa directly if importable, else None (n_e0 is then NaN and flagged)."""
    import pandas as pd
    f = config.XRAY_OUT / 'emissivity_grid.csv'
    if f.exists():
        g = pd.read_csv(f)
        g = g[g.cluster == cluster]
        if len(g):
            # nH of the grid row is used as is (flag in caller if it differs from the requested nH)
            g = g.sort_values('kT')
            return float(np.exp(np.interp(np.log(kT), np.log(g.kT), np.log(g.F1_ph_cm2_s_per_norm)))), 'grid'
    try:
        sys.path.insert(0, str(HERE))
        from emissivity import photon_flux_per_norm
        return photon_flux_per_norm(kT, z, nh22), 'sherpa'
    except Exception:
        return None, 'unavailable'


# ------------------------------------------------------------------ data containers
@dataclass
class Obs:
    name: str
    counts: np.ndarray
    exp: np.ndarray
    bkg: np.ndarray
    ra: np.ndarray            # per-pixel sky coords (deg)
    dec: np.ndarray
    omega_as2: float          # pixel area
    psrc: np.ndarray          # bool mask (True = masked) already built
    meta: dict = field(default_factory=dict)


@dataclass
class Pix:
    r: np.ndarray; c: np.ndarray; b: np.ndarray; w: np.ndarray; om: np.ndarray   # w = E*Omega


def read_regions(path):
    """CIAO region file -> list of (kind, params list) in physical coords."""
    out = []
    if not Path(path).exists():
        return out
    for ln in Path(path).read_text().splitlines():
        m = re.match(r'\s*([-!]?)(ellipse|circle)\(([^)]*)\)', ln)
        if m and m.group(1) != '-':
            out.append((m.group(2), [float(v) for v in m.group(3).replace(' ', '').split(',')]))
    return out


def _psrc_mask(shape, regs, ltm, ltv, pix_as, keep_fn, ps_max_arcsec=8.0, scale=1.0):
    """Mask pixels inside point-source ellipses (physical coords). keep_fn(x_phys, y_phys) -> True if the source must be ignored
    (near cluster centre). Extended detections (semi-major > ps_max_arcsec) are ignored: they are cluster emission."""
    ny, nx = shape
    mask = np.zeros(shape, bool)
    for kind, p in regs:
        x0, y0 = p[0], p[1]
        a = p[2]; b = p[3] if kind == 'ellipse' else p[2]
        th = np.deg2rad(p[4]) if kind == 'ellipse' and len(p) > 4 else 0.0
        if max(a, b) * pix_as * ltm[0] > ps_max_arcsec:      # physical pixel = pix_as*ltm arcsec
            continue
        if keep_fn(x0, y0):
            continue
        a *= scale; b *= scale
        ix0 = (ltm[0] * x0 + ltv[0]) - 1.0; iy0 = (ltm[1] * y0 + ltv[1]) - 1.0     # 0-based image coords
        rad = max(a, b) * ltm[0] + 1
        xs = slice(max(int(ix0 - rad), 0), min(int(ix0 + rad) + 2, nx))
        ys = slice(max(int(iy0 - rad), 0), min(int(iy0 + rad) + 2, ny))
        yy, xx = np.mgrid[ys, xs]
        px = (xx + 1 - ltv[0]) / ltm[0] - x0; py = (yy + 1 - ltv[1]) / ltm[1] - y0
        u = px * np.cos(th) + py * np.sin(th); v = -px * np.sin(th) + py * np.cos(th)
        mask[ys, xs] |= (u / a) ** 2 + (v / b) ** 2 <= 1.0
    return mask


def load_obs_dir(d, ps_max_arcsec=8.0, ps_scale=1.0, centre_radec=None, ps_core_arcsec=6.0):
    """Load one reduced obsid directory (astropy only; the data are untrusted, only numeric HDUs are used)."""
    from astropy.io import fits
    from astropy.wcs import WCS
    d = Path(d)
    with fits.open(d / '0.5-2_thresh.img') as h:
        hd = h[0].header; cnt = np.asarray(h[0].data, float)
    with fits.open(d / '0.5-2_thresh.expmap') as h:
        ex = np.asarray(h[0].data, float)
    with fits.open(d / 'bkg.img') as h:
        bk = np.asarray(h[0].data, float)
    if not (cnt.shape == ex.shape == bk.shape):
        raise ValueError(f'{d}: image/expmap/bkg shapes differ {cnt.shape} {ex.shape} {bk.shape}')
    w = WCS(hd, naxis=2)
    ny, nx = cnt.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    ra, dec = w.all_pix2world(xx, yy, 0)
    ltm = (hd.get('LTM1_1', 1.0), hd.get('LTM2_2', 1.0)); ltv = (hd.get('LTV1', 0.0), hd.get('LTV2', 0.0))
    sc = w.proj_plane_pixel_scales()
    pix_as = float(abs(sc[0].to('arcsec').value))
    meta = {}
    mf = d / 'meta.txt'
    if mf.exists():
        for ln in mf.read_text().splitlines():
            if '=' in ln:
                k, v = ln.split('=', 1); meta[k.strip()] = v.strip()

    def keep(x, y):
        if centre_radec is None:
            return False
        ix = ltm[0] * x + ltv[0] - 1; iy = ltm[1] * y + ltv[1] - 1
        r0, d0 = w.all_pix2world(ix, iy, 0)
        dx = (float(r0) - centre_radec[0]) * np.cos(np.deg2rad(centre_radec[1])) * 3600; dy = (float(d0) - centre_radec[1]) * 3600
        return np.hypot(dx, dy) < ps_core_arcsec
    ps = _psrc_mask(cnt.shape, read_regions(d / 'ptsrc.reg'), ltm, ltv, pix_as, keep, ps_max_arcsec, ps_scale)
    return Obs(d.name, cnt, ex, bk, ra, dec, pix_as ** 2, ps, meta)


def build_pixels(obs_list, centre, rmax_arcsec, e_frac=0.05):
    """Pool the pixels of all obsids within rmax of centre (ra,dec deg)."""
    R, C, B, W, O = [], [], [], [], []
    ra0, de0 = centre
    for o in obs_list:
        good_e = o.exp > e_frac * o.exp.max()
        dx = (o.ra - ra0) * np.cos(np.deg2rad(de0)) * 3600.0
        dy = (o.dec - de0) * 3600.0
        dx = (dx + 180 * 3600) % (360 * 3600) - 180 * 3600
        r = np.hypot(dx, dy)
        sel = good_e & ~o.psrc & (r < rmax_arcsec)
        R.append(r[sel]); C.append(o.counts[sel]); B.append(o.bkg[sel]); W.append(o.exp[sel] * o.omega_as2)
        O.append(np.full(sel.sum(), o.omega_as2))
    return Pix(np.concatenate(R), np.concatenate(C), np.concatenate(B), np.concatenate(W), np.concatenate(O))


def find_centre(obs_list, start, mode='centroid', radius_arcsec=30.0, niter=20, smooth_pix=3.0):
    """Iterative centroid of net (counts - bkg) within radius of the running centre, or smoothed-peak. start=(ra,dec) deg."""
    ra0, de0 = start
    if mode == 'peak':
        best = (-np.inf, start)
        for o in obs_list:
            net = np.where((o.exp > 0.05 * o.exp.max()) & ~o.psrc, o.counts - o.bkg, 0.0)
            sm = gaussian_filter(net, smooth_pix)
            dx = (o.ra - ra0) * np.cos(np.deg2rad(de0)) * 3600; dy = (o.dec - de0) * 3600
            sm = np.where(np.hypot(dx, dy) < radius_arcsec, sm, -np.inf)
            k = np.argmax(sm)
            if sm.flat[k] > best[0]:
                best = (sm.flat[k], (float(o.ra.flat[k]), float(o.dec.flat[k])))
        return best[1]
    for _ in range(niter):
        sx = sy = sw = 0.0
        for o in obs_list:
            dx = (o.ra - ra0) * np.cos(np.deg2rad(de0)) * 3600; dy = (o.dec - de0) * 3600
            s = (np.hypot(dx, dy) < radius_arcsec) & (o.exp > 0.05 * o.exp.max()) & ~o.psrc
            net = np.clip(o.counts[s] - o.bkg[s], 0, None)
            sx += (net * dx[s]).sum(); sy += (net * dy[s]).sum(); sw += net.sum()
        if sw <= 0:
            break
        ra0 += sx / sw / 3600 / np.cos(np.deg2rad(de0)); de0 += sy / sw / 3600
        if np.hypot(sx / sw, sy / sw) < 0.05:
            break
    return (ra0, de0)


# ------------------------------------------------------------------ profile
@dataclass
class Profile:
    edges: np.ndarray          # annulus edges, arcsec
    C: np.ndarray; B: np.ndarray
    Rk: np.ndarray; Wk: np.ndarray; ann: np.ndarray   # fine-bin radius, weights E*Omega, annulus index
    cov: np.ndarray            # fraction of geometric annulus area with valid pixels
    S_bkg_ref: float
    rcut: float = 0.0


def build_profile(pix, rmax, dr=0.5, min_counts=30, min_width=1.5, rcut=0.0, cov_min=0.4):
    nf = int(np.ceil(rmax / dr))
    k = np.floor(pix.r / dr).astype(int)
    ok = k < nf
    kk = k[ok]
    Cf = np.bincount(kk, pix.c[ok], nf); Bf = np.bincount(kk, pix.b[ok], nf)
    Wf = np.bincount(kk, pix.w[ok], nf); Wr = np.bincount(kk, pix.w[ok] * pix.r[ok], nf)
    Af = np.bincount(kk, pix.om[ok], nf)
    k0 = int(np.ceil(rcut / dr))
    edges_idx = [k0]; acc = 0.0
    for i in range(k0, nf):
        acc += Cf[i]
        if acc >= min_counts and (i + 1 - edges_idx[-1]) * dr >= min_width:
            edges_idx.append(i + 1); acc = 0.0
    if len(edges_idx) < 4:
        raise ValueError('too few annuli (not enough counts)')
    if edges_idx[-1] < nf and acc > 0:
        edges_idx[-1] = nf     # leftover merged into the last annulus
    edges_idx = np.array(edges_idx)
    # coverage-limited outer edge
    ne = len(edges_idx) - 1
    area = np.pi * ((edges_idx[1:] * dr) ** 2 - (edges_idx[:-1] * dr) ** 2)
    cov = np.array([Af[edges_idx[i]:edges_idx[i + 1]].sum() / area[i] for i in range(ne)])
    bad = np.where(cov < cov_min)[0]
    bad = bad[bad >= 2]
    if len(bad):
        ne = bad[0]
    edges_idx = edges_idx[:ne + 1]; cov = cov[:ne]
    fine_ann = np.full(nf, -1)
    for i in range(ne):
        fine_ann[edges_idx[i]:edges_idx[i + 1]] = i
    sel = fine_ann >= 0
    Wk = Wf[sel]
    Rk = np.where(Wf[sel] > 0, Wr[sel] / np.where(Wf[sel] > 0, Wf[sel], 1), (np.arange(nf)[sel] + 0.5) * dr)
    ann = fine_ann[sel]
    C = np.array([Cf[edges_idx[i]:edges_idx[i + 1]].sum() for i in range(ne)])
    B = np.array([Bf[edges_idx[i]:edges_idx[i + 1]].sum() for i in range(ne)])
    Wtot = Wf[edges_idx[0]:edges_idx[-1]].sum()
    return Profile(edges_idx * dr, C, B, Rk, Wk, ann, cov, float(Bf[edges_idx[0]:edges_idx[-1]].sum() / Wtot), rcut)


# ------------------------------------------------------------------ likelihood / fit
BOUNDS = dict(rc=(0.5, 2000.0), beta=(0.30, 2.0), fc=(-0.5, 3.0))


def model_counts(theta, prof):
    lnS0, lnrc, beta, fc = theta
    rc = np.exp(lnrc)
    S = np.exp(lnS0) * (1 + (prof.Rk / rc) ** 2) ** (-3 * beta + 0.5) + fc * prof.S_bkg_ref
    return np.bincount(prof.ann, S * prof.Wk, len(prof.C)) + prof.B


def _inbounds(theta):
    lnS0, lnrc, beta, fc = theta
    return (np.log(BOUNDS['rc'][0]) < lnrc < np.log(BOUNDS['rc'][1]) and BOUNDS['beta'][0] < beta < BOUNDS['beta'][1]
            and BOUNDS['fc'][0] < fc < BOUNDS['fc'][1] and -40 < lnS0 < 0)


def loglike(theta, prof):
    if not _inbounds(theta):
        return -np.inf
    mu = model_counts(theta, prof)
    if np.any(mu <= 0):
        return -np.inf
    return float(np.sum(prof.C * np.log(mu) - mu))     # Cash (constant dropped)


def mle(prof):
    c0 = prof.C[0] - prof.B[0]
    W0 = prof.Wk[prof.ann == 0].sum()
    S0g = max(c0, 1.0) / W0
    best = None
    for rcg in (5.0, 20.0, 60.0):
        for bg in (0.5, 0.7, 1.0):
            x0 = np.array([np.log(S0g), np.log(rcg), bg, 0.0])
            f = lambda t: -loglike(t, prof) if np.isfinite(loglike(t, prof)) else 1e30
            r = optimize.minimize(f, x0, method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-6, maxiter=4000, maxfev=4000))
            if best is None or r.fun < best.fun:
                best = r
    return best.x, -best.fun


def run_emcee(prof, x0, nwalk=32, nsteps=2500, burn=1000, seed=1):
    import emcee
    rng = np.random.default_rng(seed)
    scat = np.array([0.05, 0.05, 0.03, 0.05])
    p0 = []
    while len(p0) < nwalk:
        t = x0 + scat * rng.normal(size=4)
        if np.isfinite(loglike(t, prof)):
            p0.append(t)
    s = emcee.EnsembleSampler(nwalk, 4, loglike, args=(prof,))
    s.run_mcmc(np.array(p0), nsteps, progress=False)
    chain = s.get_chain(discard=burn, flat=True, thin=5)
    try:
        tau = float(np.nanmax(s.get_autocorr_time(tol=0)))
    except Exception:
        tau = np.nan
    return chain, tau


def summarize(v):
    lo, md, hi = np.percentile(v, [16, 50, 84])
    return md, 0.5 * (hi - lo)


def fit_profile(prof, nsteps=2500, nwalk=32, burn=1000, seed=1):
    xbest, ll = mle(prof)
    chain, tau = run_emcee(prof, xbest, nwalk, nsteps, burn, seed)
    S0 = np.exp(chain[:, 0]); rc = np.exp(chain[:, 1]); b = chain[:, 2]
    mu = model_counts(xbest, prof)
    cash = 2 * float(np.sum(mu - prof.C + np.where(prof.C > 0, prof.C * np.log(np.where(prof.C > 0, prof.C, 1) / mu), 0)))
    return dict(mle=xbest, S0=S0, rc_arcsec=rc, beta=b, fc=chain[:, 3], cash=cash, nann=len(prof.C),
                dof=len(prof.C) - 4, tau=tau, chain=chain)
