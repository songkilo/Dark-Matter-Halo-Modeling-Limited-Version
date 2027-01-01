"""Method-audit unit tests for the isothermal-Jeans SIDM implementation. python tests.py -> prints PASS/FAIL lines (written to outputs/analysis/sidm/tests.txt)"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parent)); import numpy as np, sidm_lib as S
from scipy.integrate import solve_ivp
res = []
def chk(name, ok, info): res.append((name, bool(ok), info)); print(('PASS' if ok else 'FAIL'), name, info, flush=True)
rho_c = 2.775e11 * 0.7 ** 2 * (0.3 * 1.3 ** 3 + 0.7)
def halo(M, c): r200 = (3 * M / (4 * np.pi * 200 * rho_c)) ** (1 / 3); rs = r200 / c; return M / (4 * np.pi * rs ** 3 * (np.log(1 + c) - c / (1 + c))), rs
# 1 universal DM-only solution vs Lane-Emden series and SIS asymptote  (eq. 9 of Robertson+21)
rho_s, rs = halo(1e15, 4.0); r1 = np.array([0.05]); a, b, cv = S.solve_match(rho_s * np.ones(1), rs * np.ones(1), r1, S.NOBARY)
u1, lm, tab = S._integrate(a, b, r1, S.NOBARY, n=240, store=True); r0 = np.sqrt(np.exp(b) / (4 * np.pi * S.G * np.exp(a)))[0]; r = np.exp(np.linspace(np.log(min(2e-4, 0.02 * r1[0])), np.log(r1[0]), 241)); x = r / r0
f_num = np.exp(tab[:, 0] - a[0]); xs = 0.5; i = np.argmin(abs(x - xs)); ser = np.exp(-x[i] ** 2 / 6 + x[i] ** 4 / 120 - x[i] ** 6 / 1890)
chk('Lane-Emden core series (x~0.5)', abs(f_num[i] / ser - 1) < 2e-3, f'x={x[i]:.3f} f_num={f_num[i]:.5f} series={ser:.5f}')
sol = solve_ivp(lambda t, y: [y[1], -2 * y[1] / max(t, 1e-12) - np.exp(y[0])], [1e-6, 40], [0, 0], rtol=1e-11, atol=1e-13, dense_output=True)
xx = np.geomspace(0.1, 10, 7); f_ref = np.exp(sol.sol(xx)[0]); S0 = S._integrate(np.zeros(7), np.log(4 * np.pi * S.G) * np.ones(7) , 10 * np.ones(7), S.NOBARY, n=2000, r_in=1e-6, store=True)   # rho0=1, sig0^2=4piG -> r0=1
rr = np.exp(np.linspace(np.log(1e-6), np.log(10), 2001)); fN = np.interp(np.log(xx), np.log(rr), np.exp(S0[2][:, 0]))
chk('universal isothermal f(x) vs scipy ODE (0.1<x<10)', np.max(abs(fN / f_ref - 1)) < 1e-4, f'max rel diff {np.max(abs(fN / f_ref - 1)):.1e}; x^2 f(10)={100 * f_ref[-1]:.3f} (SIS -> 2)')
# 2 NFW limit
from sidm_pre import SIDM  # noqa (registers model)
import sidm_pre as SP
for sm in (0.01, 0.1, 1.0):
    rg = np.geomspace(0.001, 0.3, 40); rr1 = np.array([0.0001])
    # find r1 with sigma/m_eff = sm by bisection
    lo, hi = 1e-4, 1.0
    for _ in range(40):
        mid = np.sqrt(lo * hi); a, b, c_ = S.solve_match(rho_s * np.ones(1), rs * np.ones(1), np.array([mid]), S.NOBARY); v = S.sigma_m_eff(rho_s, rs, mid, b)[0]; (lo, hi) = (mid, hi) if v < sm else (lo, mid)
    r1m = mid; a, b, c_ = S.solve_match(rho_s * np.ones(1), rs * np.ones(1), np.array([r1m]), S.NOBARY); tb = S._integrate(a, b, np.array([r1m]), S.NOBARY, store=True)[2][:, 0]
    dS = S.delta_sigma(rg, rho_s, rs, r1m, tb); from profiles import NFW as N_; Sn = N_.sigma(rg, (rho_s, rs)); i20 = np.argmin(abs(rg - 0.02)); i100 = np.argmin(abs(rg - 0.1))
    print(f'  sigma/m_eff={sm}: r1={1e3*r1m:.1f} kpc  dSigma/Sigma(20kpc)={dS[i20]/Sn[i20]:+.4f}  (100kpc)={dS[i100]/Sn[i100]:+.4f}  sigma0={np.exp(b[0]/2):.0f} km/s  rho0/rho_s={np.exp(a[0])/rho_s:.0f}')
    if sm == 0.01: chk('NFW limit: |dSigma/Sigma| (R=20 kpc) < 1% at sigma/m=0.01', abs(dS[i20] / Sn[i20]) < 0.01, f'{dS[i20]/Sn[i20]:+.4f}')
    # 3 continuity & mass conservation
    rA = np.linspace(0, 1, 2001)[1:] * r1m; 
    if sm == 1.0:
        chk('rho continuous at r1 (iso vs NFW)', abs(np.exp(tb[-1]) / S.nfw_rho(r1m, rho_s, rs) - 1) < 1e-5, f'{np.exp(tb[-1]) / S.nfw_rho(r1m, rho_s, rs) - 1:+.1e}')
        lrr = np.linspace(np.log(min(2e-4, 0.02 * r1m)), np.log(r1m), 241); rrr = np.exp(lrr); Mi = np.trapezoid(4 * np.pi * rrr ** 3 * np.exp(tb), lrr) + 4 * np.pi / 3 * np.exp(tb[0]) * rrr[0] ** 3
        chk('M_iso(<r1) = M_NFW(<r1)', abs(Mi / S.nfw_m(r1m, rho_s, rs) - 1) < 2e-3, f'{Mi / S.nfw_m(r1m, rho_s, rs) - 1:+.1e}')
        Rg = np.geomspace(1e-4, r1m * 0.9999, 600); dd = S.delta_sigma(Rg, rho_s, rs, r1m, tb); tot = np.trapezoid(2 * np.pi * Rg * dd, Rg)
        chk('projected mass conservation: int dSigma 2piR dR ~ 0 (rel. to M_NFW(<r1))', abs(tot) / S.nfw_m(r1m, rho_s, rs) < 5e-3, f'{tot / S.nfw_m(r1m, rho_s, rs):+.1e}')
        # independent solve_ivp check of the matched solution
        Gc = S.G; s2 = np.exp(b[0]); rho0 = np.exp(a[0])
        def rhs(r, y): return [-y[0] * Gc * y[1] / (s2 * r ** 2), 4 * np.pi * r ** 2 * y[0]]
        r_in = 1e-5; sl = solve_ivp(rhs, [r_in, r1m], [rho0, 4 * np.pi / 3 * rho0 * r_in ** 3], rtol=1e-11, atol=[1e-3, 1e-3], method='DOP853')
        chk('independent DOP853 integration satisfies both matches', abs(sl.y[0, -1] / S.nfw_rho(r1m, rho_s, rs) - 1) < 1e-4 and abs(sl.y[1, -1] / S.nfw_m(r1m, rho_s, rs) - 1) < 1e-4, f'drho {sl.y[0,-1]/S.nfw_rho(r1m,rho_s,rs)-1:+.1e} dM {sl.y[1,-1]/S.nfw_m(r1m,rho_s,rs)-1:+.1e}')
# 4 baryon case with real A209 baryons: independent check
bar = S.Baryons(2e12, 0.026, (1.5e13, 0.29, 1.0)); r1b = np.array([0.08]); a, b, c_ = S.solve_match(rho_s * np.ones(1), rs * np.ones(1), r1b, bar)
s2 = np.exp(b[0]); rho0 = np.exp(a[0])
def rhs2(r, y): return [-y[0] * S.G * (y[1] + float(bar.M(r))) / (s2 * r ** 2), 4 * np.pi * r ** 2 * y[0]]
sl = solve_ivp(rhs2, [1e-5, r1b[0]], [rho0, 4 * np.pi / 3 * rho0 * 1e-15], rtol=1e-11, atol=[1e-3, 1e-3], method='DOP853')
chk('with baryons: independent integration, matches', c_[0] and abs(sl.y[0, -1] / S.nfw_rho(r1b[0], rho_s, rs) - 1) < 5e-3 and abs(sl.y[1, -1] / S.nfw_m(r1b[0], rho_s, rs) - 1) < 5e-3, f'drho {sl.y[0,-1]/S.nfw_rho(r1b[0],rho_s,rs)-1:+.1e} dM {sl.y[1,-1]/S.nfw_m(r1b[0],rho_s,rs)-1:+.1e}; rho0 baryons/noBar = {rho0:.2e}')
# 5 Robertson+21 Fig.1 halo: M200=1.9e13, c=5.5, sigma/m=1, 7.5 Gyr -> their axis ranges log rho0 in [6,8] Msun/kpc3, log sigma0 in [2.5,3.0]?? (axis windows) : report
rho_cz = 2.775e11 * 0.7 ** 2 * 1.0; r200 = (3 * 1.9e13 / (4 * np.pi * 200 * rho_cz)) ** (1 / 3); rs2 = r200 / 5.5; rho_s2 = 1.9e13 / (4 * np.pi * rs2 ** 3 * (np.log(6.5) - 5.5 / 6.5))
smt = 1.0 * 7.5 / S.TREF; lo, hi = 1e-4, 3.0
for _ in range(40):
    mid = np.sqrt(lo * hi); a, b, c_ = S.solve_match(rho_s2 * np.ones(1), rs2 * np.ones(1), np.array([mid]), S.NOBARY); v = S.sigma_m_eff(rho_s2, rs2, mid, b)[0]; (lo, hi) = (mid, hi) if v < smt else (lo, mid)
print(f'  Robertson+21 Fig.1 halo (M200=1.9e13,c=5.5,1 cm2/g,7.5 Gyr): r1={1e3*mid:.1f} kpc, rho0={np.exp(a[0])*1e-9:.2e} Msun/kpc3 (log {np.log10(np.exp(a[0])*1e-9):.2f}), sigma0={np.exp(b[0]/2):.0f} km/s (log {np.log10(np.exp(b[0]/2)):.2f}), rs={rs2*1e3:.0f} kpc')
open(pathlib.Path(__file__).parents[3] / 'outputs/analysis/sidm/tests.txt', 'w').write('\n'.join(f"{'PASS' if o else 'FAIL'}  {n}  {i}" for n, o, i in res))
