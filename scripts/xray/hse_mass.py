"""Gas masses and M500 for beta-model gas fits (outputs/xray/gas_fits.csv): isothermal HSE + Y_X-M500 + M500-T. Re-runnable.
Uses the core_excised==0 fit per cluster. Units Mpc, Msun, keV.
HSE: M(<r)=3 beta kT r/(G mu mp) x^2/(1+x^2), mu=0.6, Delta vs Delta*rho_c(z) (config.COSMO). M_hb = M_HSE/(1-b), 1-b~N(0.8,0.1).
MC (4000) over beta, rc, ne0, T and relation parameters. NO emcee chains are saved by run_cluster.py (checked), so the beta-rc covariance
is ASSUMED: correlation RHO_BRC=+0.8 between beta and rc (typical beta-model degeneracy), applied to the reported 1-sigma errors.
T error: published 15%; spectral fit err (+) 15% syst; assumed 15%.
Y_X: Mgas(<r500) from integrating ne (mu_e=1.17) x T; Arnaud+2010: E(z)^(2/5) M500 = 10^14.567 (Y_X/2e14 Msun keV)^0.561 Msun (+-0.010, +-0.018; verified vs arXiv:0910.1234 Eq.2; h70 factors neglected), intrinsic scatter sigma_lnM=0.07 (assumed ~ Arnaud+10 Y_X-M scatter). Solved by fixed-point iteration.
M-T: Vikhlinin+2009: E(z) M500 = 3.02e14/h Msun (T/5keV)^1.53, h = config.COSMO.h (hse_masses.csv was made with h = 0.72: M-T masses 6% low, used for CL1137.5+3000 and Lynx2 only, <1% of their shear), alpha+-0.08, M0 +-4%; intrinsic scatter sigma_lnM=0.20 assumed
 (T not core-excised, mixed samples).
M500_adopted: Y_X; M-T if Mgas bad (no ne0, no convergence, fgas(<r500) outside 0.03-0.25); NaN if T assumed AND prior_edge (beta>1.2)."""
import sys, warnings, zlib
warnings.filterwarnings('ignore', category=RuntimeWarning)
from pathlib import Path
import numpy as np, pandas as pd
import astropy.units as u, astropy.constants as c
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config

MU, MUE, NMC, RNG = 0.6, 1.17, 4000, np.random.default_rng(42)
T_FRAC, SPEC_SYS, ONE_MB, ONE_MB_SIG, RHO_BRC = 0.15, 0.15, 0.8, 0.1, 0.8
S_YX, S_MT = 0.07, 0.20
OUT = config.XRAY_OUT / 'hse_masses.csv'
K = (u.keV / (c.G * MU * c.m_p)).to(u.Msun / u.Mpc).value
MPCM3 = (c.m_p * 1 / u.cm ** 3).to(u.Msun / u.Mpc ** 3).value  # m_p*(1 cm^-3) in Msun/Mpc^3
RG = np.geomspace(1e-3, 10, 400)  # Mpc grid for Mgas integrals
H70 = config.COSMO.H0.value / 70

def solve(A, rc, rho, delta):
    lo, hi = np.full_like(A, 1e-3), np.full_like(A, 1e2)
    for _ in range(60):
        mid = np.sqrt(lo * hi); x2 = (mid / rc) ** 2
        f = A * mid * x2 / (1 + x2) - delta * 4 * np.pi / 3 * rho * mid ** 3
        up = f > 0
        lo = np.where(up, mid, lo); hi = np.where(up, hi, mid)
    r = np.sqrt(lo * hi); x2 = (r / rc) ** 2
    x2l = (1e-3 / rc) ** 2
    ok = A * 1e-3 * x2l / (1 + x2l) - delta * 4 * np.pi / 3 * rho * 1e-3 ** 3 > 0
    r = np.where(ok, r, np.nan)
    return r, A * r * x2 / (1 + x2)

def mgas_table(ne0, rc, beta):
    """cumulative Mgas(<RG) [Msun], shape (N, len(RG)); trapezoid in log r."""
    ne = ne0[:, None] * (1 + (RG[None] / rc[:, None]) ** 2) ** (-1.5 * beta[:, None])
    integ = 4 * np.pi * MUE * MPCM3 * ne * RG[None] ** 3  # d/dlnr
    dl = np.diff(np.log(RG))
    cum = np.concatenate([np.zeros((len(ne0), 1)), np.cumsum(0.5 * (integ[:, 1:] + integ[:, :-1]) * dl, axis=1)], axis=1)
    return cum + (integ[:, :1] / 3)  # analytic r^3 core piece below RG[0]

def mgas_at(cum, r):
    lr = np.log(np.clip(r, RG[0], RG[-1])); pos = (lr - np.log(RG[0])) / (np.log(RG[-1]) - np.log(RG[0])) * (len(RG) - 1)
    i = np.clip(np.floor(pos).astype(int), 0, len(RG) - 2); w = pos - i
    a = np.take_along_axis(cum, i[:, None], 1)[:, 0]; b = np.take_along_axis(cum, i[:, None] + 1, 1)[:, 0]
    return a + w * (b - a)

def yx_mass(cum, T, rho, Ez, A, B):
    M = np.full(len(T), 5e14)
    for _ in range(80):
        r = (3 * M / (4 * np.pi * 500 * rho)) ** (1 / 3)
        Y = mgas_at(cum, r) * T
        Mn = 10 ** B * (Y / 2e14) ** A / Ez ** 0.4      # Arnaud+10 Eq.2: E^(2/5) M500 = 10^B (Y_X/2e14)^A
        M = np.exp(0.5 * np.log(M) + 0.5 * np.log(Mn))
    r = (3 * M / (4 * np.pi * 500 * rho)) ** (1 / 3)
    conv = np.abs(np.log(Mn / M)) < 1e-3
    return np.where(conv, M, np.nan), r, mgas_at(cum, r)

def q(a):
    if np.mean(np.isfinite(a)) < 0.5: return np.nan, np.nan, np.nan
    p = np.nanpercentile(a, [16, 50, 84]); return p[1], p[1] - p[0], p[2] - p[1]

def main():
    g = pd.read_csv(config.XRAY_OUT / 'gas_fits.csv')
    if 'core_excised' in g: g = g[g.core_excised.fillna(0) == 0]
    g = g.drop_duplicates('name', keep='last')
    rows = []
    global RNG
    for _, r in g.iterrows():
        RNG = np.random.default_rng(7 + zlib.crc32(str(r['name']).encode()) % 100000)   # per-cluster seed (reproducible)
        src, T = r.T_source, r.T_keV_used
        if src == 'spectral':
            e = np.nanmean([r.T_spec_lo, r.T_spec_hi]); sT = np.hypot(e if np.isfinite(e) else T_FRAC * T, SPEC_SYS * T)
        else:
            sT = T_FRAC * T
        z1, z2 = RNG.normal(size=NMC), RNG.normal(size=NMC); z2 = RHO_BRC * z1 + np.sqrt(1 - RHO_BRC ** 2) * z2
        beta = np.clip(r.beta + r.beta_err * z1, 0.2, None)
        rc = np.clip(r.rc_kpc + r.rc_kpc_err * z2, 1, None) / 1e3
        Ts = np.clip(RNG.normal(T, sT, NMC), 0.3, None)
        onemb = np.clip(RNG.normal(ONE_MB, ONE_MB_SIG, NMC), 0.4, None)
        rho = config.COSMO.critical_density(r.z).to(u.Msun / u.Mpc ** 3).value; Ez = float(config.COSMO.efunc(r.z))
        A = 3 * beta * K * Ts
        r5, m5 = solve(A, rc, rho, 500); r2, m2 = solve(A, rc, rho, 200)
        a, b, cc = q(m5); a2, b2, c2 = q(m2); ar, br, cr = q(r5); am, bm, cm = q(m5 / onemb)
        # Y_X
        ne0 = np.clip(RNG.normal(r.n_e0, r.n_e0_err, NMC), 0, None) if np.isfinite(r.n_e0) and r.n_e0 > 0 else np.full(NMC, np.nan)
        if np.isfinite(ne0).all():
            cum = mgas_table(ne0, rc, beta)
            Ay, By = RNG.normal(0.561, 0.018, NMC), RNG.normal(14.567, 0.010, NMC)
            Myx, ryx, mg = yx_mass(cum, Ts, rho, Ez, Ay, By)
            Myx = Myx * np.exp(RNG.normal(0, S_YX, NMC)); fg = mg / Myx
        else:
            Myx = ryx = mg = fg = np.full(NMC, np.nan)
        # M-T
        Mmt = 3.02e14 / config.COSMO.h * (Ts / 5) ** RNG.normal(1.53, 0.08, NMC) * RNG.normal(1, 0.04, NMC) / Ez * np.exp(RNG.normal(0, S_MT, NMC))
        yx, yxl, yxh = q(Myx); mt, mtl, mth = q(Mmt); mgm = q(mg)[0]; fgm = q(fg)[0]
        mgas_bad = (not np.isfinite(yx)) or not (0.03 < fgm < 0.25)
        prior_edge = bool(r.beta > 1.2); assumed = src == 'assumed_default'
        if assumed and prior_edge: ad, adl, adh, how = np.nan, np.nan, np.nan, 'none'
        elif not mgas_bad: ad, adl, adh, how = yx, yxl, yxh, 'Y_X'
        else: ad, adl, adh, how = mt, mtl, mth, 'M-T'
        rows.append(dict(name=r['name'], z=r.z, T_keV=T, T_err_keV=sT, T_source=src, T_syst_extra=int(src == 'spectral'),
            beta=r.beta, rc_kpc=r.rc_kpc, r500_Mpc=ar, r500_lo=br, r500_hi=cr,
            M500_Msun=a, M500_lo=b, M500_hi=cc, M200_Msun=a2, M200_lo=b2, M200_hi=c2,
            M500_hb_Msun=am, M500_hb_lo=bm, M500_hb_hi=cm, M500_fracerr=(b + cc) / 2 / a,
            Mgas500_Msun=mgm, fgas500=fgm, M500_YX_Msun=yx, M500_YX_lo=yxl, M500_YX_hi=yxh,
            M500_MT_Msun=mt, M500_MT_lo=mtl, M500_MT_hi=mth,
            M500_adopted_Msun=ad, M500_adopted_lo=adl, M500_adopted_hi=adh, adopted_method=how,
            extrapolated=int(ar > r.rmax_kpc / 1e3) if np.isfinite(ar) else int(True), prior_edge=int(prior_edge),
            hse_flag=';'.join(f for f, t in [('no_r500_root', not np.isfinite(ar)), ('mgas_bad', mgas_bad)] if t), flags=r.get('flags', '')))
    d = pd.DataFrame(rows); d.to_csv(OUT, index=False)
    n = len(d); fe = d.M500_fracerr
    def rat(col, m):
        x = np.log(d[col] / d.M500_Msun)[m].dropna(); return f'{np.exp(x.median()):.2f} (scatter {x.std():.2f} dex-ln, N={len(x)})'
    allm = pd.Series(True, index=d.index); good = (d.extrapolated == 0) & (d.T_source != 'assumed_default')
    ex = d.extrapolated == 1
    lines = ['# Gas-fit masses (HSE, Y_X, M-T)', '',
        f'- N clusters: {n}; valid HSE M500: {int(d.M500_Msun.notna().sum())}; extrapolated (r500 > fit rmax): {int(d.extrapolated.sum())}; prior_edge (beta>1.2): {int(d.prior_edge.sum())}. T source: ' + ', '.join(f'{k} {v}' for k, v in d.T_source.value_counts().items()),
        f'- Median fractional errors (1 sigma, MC): HSE {fe.median():.2f} (published {fe[d.T_source=="published"].median():.2f}, spectral {fe[d.T_source=="spectral"].median():.2f}, assumed {fe[d.T_source=="assumed_default"].median():.2f}); '
        f'Y_X {((d.M500_YX_lo+d.M500_YX_hi)/2/d.M500_YX_Msun).median():.2f}; M-T {((d.M500_MT_lo+d.M500_MT_hi)/2/d.M500_MT_Msun).median():.2f}; adopted {((d.M500_adopted_lo+d.M500_adopted_hi)/2/d.M500_adopted_Msun).median():.2f}',
        f'- Median M500: HSE {d.M500_Msun.median():.2e}, Y_X {d.M500_YX_Msun.median():.2e}, M-T {d.M500_MT_Msun.median():.2e}, adopted {d.M500_adopted_Msun.median():.2e} Msun; median M200/M500 (HSE) {(d.M200_Msun/d.M500_Msun).median():.2f}',
        f'- Ratio Y_X/HSE, all: {rat("M500_YX_Msun", allm)}; non-extrapolated & T measured: {rat("M500_YX_Msun", good)}; extrapolated: {rat("M500_YX_Msun", ex)}',
        f'- Ratio M-T/HSE, all: {rat("M500_MT_Msun", allm)}; non-extrapolated & T measured: {rat("M500_MT_Msun", good)}; extrapolated: {rat("M500_MT_Msun", ex)}',
        f'- Adopted method: ' + ', '.join(f'{k} {v}' for k, v in d.adopted_method.value_counts().items()),
        f'- Hydrostatic-bias column M500_hb = M500_HSE/(1-b), 1-b=0.8+-0.1.',
        '- Assumptions: beta-rc correlation +0.8 ASSUMED (no emcee chains saved by run_cluster.py); intrinsic scatter sigma_lnM Y_X 0.07, M-T 0.20 (assumed, in the errors); spectral T +15% syst.',
        '- Y_X adopted unless Mgas bad (fgas<0.03 or >0.25, no ne0, no convergence) -> M-T; NaN if T assumed AND beta>1.2.']
    big = d[(d.M500_Msun > 3e15) | (d.M500_Msun < 1e13) | d.hse_flag.ne('') | (d.M500_adopted_Msun.isna())]
    lines += ['', '## Outliers / flagged (HSE M500 >3e15 or <1e13, HSE flags, no adopted value)']
    lines += [f'- {r["name"]}: HSE={r.M500_Msun:.2e}, YX={r.M500_YX_Msun:.2e}, MT={r.M500_MT_Msun:.2e}, fgas={r.fgas500:.2f}, T={r.T_keV:.1f} ({r.T_source}), beta={r.beta:.2f}, {r.hse_flag}, adopted={r.adopted_method}' for _, r in big.iterrows()] or ['- none']
    (config.XRAY_OUT / 'hse_summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))

if __name__ == '__main__':
    main()
