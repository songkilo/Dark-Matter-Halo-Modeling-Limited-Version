"""Two-component (double) beta fit to the Chandra SB profile, same data/likelihood/priors as sb_profile_fit.py (Cash, emcee, BOUNDS).

Model (shared beta; Mohr+99 ApJ 517,627 / La Roque+06 ApJ 652,917 double-beta, here with common beta):
    ne^2(r) = ne01^2 (1+r^2/rc1^2)^(-3b) + ne02^2 (1+r^2/rc2^2)^(-3b),  rc1 < rc2
    S(R)    = S1 (1+R^2/rc1^2)^(-3b+1/2) + S2 (1+R^2/rc2^2)^(-3b+1/2) + fc*S_bkg_ref
Shared beta keeps 6 params (not 7) so low-count clusters stay constrained; the cored+extended pair already frees the shape
(flat outer beta~2 fits of cool-core/merger clusters come from forcing one component). Si -> ne0i via s0_to_ne0 (own rc_i, shared b).
Priors: flat in ln S_i, ln rc_i, b, fc with sb_profile_fit.BOUNDS; ordering rc1<rc2 breaks label switching.
"""
import numpy as np
from scipy import optimize
import sb_profile_fit as S

LO, HI = np.log(S.BOUNDS['rc'][0]), np.log(S.BOUNDS['rc'][1])


def model_counts2(th, prof):
    l1, r1, l2, r2, b, fc = th
    e = 0.5 - 3 * b
    Sx = (np.exp(l1) * (1 + (prof.Rk / np.exp(r1)) ** 2) ** e + np.exp(l2) * (1 + (prof.Rk / np.exp(r2)) ** 2) ** e
          + fc * prof.S_bkg_ref)
    return np.bincount(prof.ann, Sx * prof.Wk, len(prof.C)) + prof.B


def loglike2(th, prof):
    l1, r1, l2, r2, b, fc = th
    if not (LO < r1 < r2 < HI and S.BOUNDS['beta'][0] < b < S.BOUNDS['beta'][1] and S.BOUNDS['fc'][0] < fc < S.BOUNDS['fc'][1]
            and -40 < l1 < 0 and -40 < l2 < 0):
        return -np.inf
    mu = model_counts2(th, prof)
    if np.any(mu <= 0):
        return -np.inf
    return float(np.sum(prof.C * np.log(mu) - mu))


def mle2(prof):
    S0g = max(prof.C[0] - prof.B[0], 1.0) / prof.Wk[prof.ann == 0].sum()
    best = None
    for rc1 in (4.0, 12.0, 30.0):
        for rc2 in (60.0, 150.0):
            for b in (0.6, 0.9):
                x0 = np.array([np.log(S0g * 0.7), np.log(rc1), np.log(S0g * 0.3), np.log(rc2), b, 0.0])
                f = lambda t: -loglike2(t, prof) if np.isfinite(loglike2(t, prof)) else 1e30
                r = optimize.minimize(f, x0, method='Nelder-Mead', options=dict(xatol=1e-4, fatol=1e-6, maxiter=8000, maxfev=8000))
                if best is None or r.fun < best.fun:
                    best = r
    return best.x, -best.fun


def fit_profile2(prof, nsteps=4000, nwalk=48, burn=2000, seed=1):
    import emcee
    xb, ll = mle2(prof)
    rng = np.random.default_rng(seed)
    scat = np.array([0.05, 0.05, 0.05, 0.05, 0.03, 0.05]); p0 = []
    while len(p0) < nwalk:
        t = xb + scat * rng.normal(size=6)
        if np.isfinite(loglike2(t, prof)):
            p0.append(t)
    s = emcee.EnsembleSampler(nwalk, 6, loglike2, args=(prof,))
    s.run_mcmc(np.array(p0), nsteps, progress=False)
    ch = s.get_chain(discard=burn, flat=True, thin=5)
    try:
        tau = float(np.nanmax(s.get_autocorr_time(tol=0)))
    except Exception:
        tau = np.nan
    mu = model_counts2(xb, prof); C = prof.C
    cash = 2 * float(np.sum(mu - C + np.where(C > 0, C * np.log(np.where(C > 0, C, 1) / mu), 0)))
    return dict(mle=xb, chain=ch, tau=tau, cash=cash, nann=len(C), dof=len(C) - 6)


def mgas_mpc(ne01, rc1, ne02, rc2, beta, r_mpc=1.0, mue=1.17):
    """Mgas(<r) [Msun] for arrays (ne in cm^-3, rc in kpc), spherical integral of ne=sqrt(ne^2 sum). Same constants as hse_mass.py."""
    import astropy.units as u, astropy.constants as c
    mp = (c.m_p / u.cm ** 3).to(u.Msun / u.Mpc ** 3).value
    r = np.geomspace(1e-4, r_mpc, 500)
    ne01, rc1, ne02, rc2, beta = [np.atleast_1d(x)[:, None] for x in (ne01, rc1, ne02, rc2, beta)]
    ne = np.sqrt(ne01 ** 2 * (1 + (r / (rc1 / 1e3)) ** 2) ** (-3 * beta) + ne02 ** 2 * (1 + (r / (rc2 / 1e3)) ** 2) ** (-3 * beta))
    return 4 * np.pi * mue * mp * np.trapezoid(ne * r ** 2, r, axis=1)
