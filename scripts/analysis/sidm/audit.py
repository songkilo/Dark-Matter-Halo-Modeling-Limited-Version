"""Method-audit numbers: (1) r1 definition variant (isothermal sigma0 vs NFW Loekas-Mamon sigma_1D at r1), (2) baryon impact, (3) core size / v_rel table. python audit.py"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parent)); import numpy as np, sidm_lib as S
from scipy.special import spence
from scipy.optimize import brentq
rho_c = 2.775e11 * 0.7 ** 2 * (0.3 * 1.3 ** 3 + 0.7)
def halo(M, c): r200 = (3 * M / (4 * np.pi * 200 * rho_c)) ** (1 / 3); rs = r200 / c; return M / (4 * np.pi * rs ** 3 * (np.log(1 + c) - c / (1 + c))), rs, r200
def sig1d_nfw(x, c, M200, r200):
    """Loekas & Mamon 2001 isotropic NFW sigma_1D (km/s) at x=r/rs"""
    g = 1 / (np.log(1 + c) - c / (1 + c)); Li2 = spence(1 + x)          # Li2(-x) = spence(1+x)
    br = np.pi ** 2 - np.log(x) - 1 / x - 1 / (1 + x) ** 2 - 6 / (1 + x) + (1 + 1 / x ** 2 - 4 / x - 2 / (1 + x)) * np.log(1 + x) + 3 * np.log(1 + x) ** 2 + 6 * Li2
    return np.sqrt(0.5 * g * c * x * (1 + x) ** 2 * S.G * M200 / r200 * br)
def r1_for(rho_s, rs, sm, bar, how='iso', c=4.7, M=1e15, r200=None):
    def f(lr):
        r1 = np.exp(lr); a, b, cv = S.solve_match(np.array([rho_s]), np.array([rs]), np.array([r1]), bar)
        if how == 'iso': return np.log10(S.sigma_m_eff(rho_s, rs, np.array([r1]), b)[0] / sm)
        sg = sig1d_nfw(r1 / rs, c, M, r200); return np.log10(1 / (S.nfw_rho(r1, rho_s, rs) * 4 / np.sqrt(np.pi) * sg * S.KMS_GYR * S.TREF) / S.CM2G / sm)
    lr = brentq(f, np.log(5e-4), np.log(1.5 * rs), xtol=1e-4); r1 = np.exp(lr); a, b, cv = S.solve_match(np.array([rho_s]), np.array([rs]), np.array([r1]), bar); return r1, a[0], b[0]
out = []
c, M = 4.7, 10 ** 15.0; rho_s, rs, r200 = halo(M, c); bar = S.Baryons(2e12, 0.026, (1.5e13, 0.29, 1.0)); lines = []
lines.append(f'halo M200={M:.1e} c={c} r200={r200*1e3:.0f} kpc rs={rs*1e3:.0f} kpc; BCG Hernquist 2e12 Msun a=26 kpc + gas closure (core 10 kpc); t_age=5 Gyr')
lines.append('sigma/m | DM-only: r1[kpc] r_half[kpc] sig0 vrel | +baryons: r1 r_half sig0 vrel | r1-def NFW-sigma1D: r1(DM-only) , ratio sm_iso/sm_NFW at same r1')
for sm in (0.03, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0):
    row = [f'{sm:5.2f}']
    for bb in (S.NOBARY, bar):
        r1, a, b = r1_for(rho_s, rs, sm, bb); tb = S._integrate(np.array([a]), np.array([b]), np.array([r1]), bb, store=True)[2][:, 0]
        r = np.exp(np.linspace(np.log(min(2e-4, 0.02 * r1)), np.log(r1), 241)); rh = np.interp(0.5, (np.exp(tb) / np.exp(tb[0]))[::-1], r[::-1]) if False else r[np.argmin(abs(np.exp(tb) / np.exp(tb[0]) - 0.5))]
        row.append(f'{r1*1e3:6.1f} {rh*1e3:6.1f} {np.exp(b/2):5.0f} {4/np.sqrt(np.pi)*np.exp(b/2):5.0f} |')
    r1n, a, b = r1_for(rho_s, rs, sm, S.NOBARY, 'nfw', c, M, r200); r1i, a2, b2 = r1_for(rho_s, rs, sm, S.NOBARY, 'iso')
    sg = sig1d_nfw(r1i / rs, c, M, r200); row.append(f'{r1n*1e3:6.1f} vs {r1i*1e3:6.1f} (iso); sigma0/sigma1D_NFW(r1)={np.exp(b2/2)/sg:.2f}')
    lines.append(' '.join(row))
print('\n'.join(lines)); open(pathlib.Path(__file__).parents[3] / 'outputs/analysis/sidm/audit_table.txt', 'w').write('\n'.join(lines))
