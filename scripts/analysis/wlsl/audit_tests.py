"""Audit B: unit tests of bcg2.py machinery (Hernquist, gNFW projection/mean Sigma, theta_E) vs independent calculations.
python audit_tests.py  -> prints a summary (also written to outputs/analysis/wlsl/audit_tests.txt)"""
import sys, warnings; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent)); warnings.filterwarnings('ignore')
import numpy as np, lib, bcg2, mf
from lib import T, P
from scipy import integrate, special
import shear_model as SM
import astropy.units as u
from astropy.cosmology import FlatLambdaCDM
import config
out = []
def pr(*a):
    s = ' '.join(str(x) for x in a); print(s); out.append(s)

# ---- 1. Hernquist: analytic Sigma vs LOS integral of rho = M a / (2 pi r (r+a)^3); M2D vs mean-in-grid
M, a = 1e12, 0.015
rho = lambda r: M * a / (2 * np.pi * r * (r + a) ** 3)
Rt = np.array([0.001, 0.005, 0.015, 0.05, 0.2])
Sn = np.array([2 * integrate.quad(lambda l: rho(np.hypot(R, l)), 0, np.inf, limit=400)[0] for R in Rt])
Sa = SM.hernquist_sigma(Rt, M, a)
pr('1a Hernquist Sigma max rel err (analytic vs LOS quad):', f'{np.max(np.abs(Sa / Sn - 1)):.2e}')
Hn = T._mean_in(T.RG, SM.hernquist_sigma(T.RG, M, a))
def m2d_h(R):  # analytic projected mass (Hernquist 1990): M s^2/(1-s^2) * (-1 + X(s)/... ) via numeric of Sigma
    return np.array([integrate.quad(lambda r: 2 * np.pi * r * SM.hernquist_sigma(r, M, a), 0, x, limit=400, points=[a] if x > a else None)[0] for x in np.atleast_1d(R)])
Rm = np.array([0.003, 0.01, 0.03, 0.1, 0.3]); mn = np.interp(Rm, T.RG, Hn * np.pi * T.RG ** 2)
s = Rm / a; X = np.where(s < 1, np.arccosh(1 / np.minimum(s, .999999)) / np.sqrt(np.abs(1 - s * s)), np.arccos(1 / np.maximum(s, 1.000001)) / np.sqrt(np.abs(s * s - 1)))
m_an = M * s * s / (s * s - 1) * (-1 + X) * (-1) * -1  # placeholder, replaced below
m_an = M * s * s * (1 - X) / (s * s - 1)               # Hernquist 1990 eq. 39-ish: M(<R)=M s^2 (1-X)/(s^2-1) ... checked numerically below
pr('1b Hernquist M2D(<R) grid-mean vs direct quad rel err:', np.array2string(mn / m2d_h(Rm) - 1, precision=1))
pr('1c  vs closed form s^2(1-X)/(s^2-1):', np.array2string(mn / m_an - 1, precision=1))
pr('1d Hernquist total-mass closure M2D(R=20 Mpc)/M:', f'{np.interp(20, T.RG, Hn * np.pi * T.RG ** 2) / M:.4f}')

# ---- 2. gNFW projection (profiles.GNFW.sigma, table-based) vs independent quad, and mean-in at small R
def sig_quad(g, rho_s, rs, R):
    f = lambda l: (np.hypot(R, l) / rs) ** -g * (1 + np.hypot(R, l) / rs) ** (g - 3)
    return 2 * rho_s * rs * integrate.quad(f, 0, np.inf, limit=500)[0] / rs * rs / rs * rs / rs if False else 2 * rho_s * integrate.quad(f, 0, np.inf, limit=500, epsabs=0, epsrel=1e-10)[0]
rs = 0.4
for g in (1.0, 1.43, 1.8):
    Rt = np.array([0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0])
    Sq = np.array([sig_quad(g, 1.0, rs, R) for R in Rt]); St = P.GNFW.sigma(Rt, (1.0, rs, g))
    pr(f'2a gNFW g={g} Sigma table vs quad, rel err @ R=1,3,10,30,100,300,1000 kpc:', np.array2string(St / Sq - 1, precision=1))
    Sg = P.GNFW.sigma(T.RG, (1.0, rs, g)); mi = T._mean_in(T.RG, Sg) * np.pi * T.RG ** 2
    # direct M2D from quad of Sigma_quad starting at 0 (integrable for g<2): use 3-D mass identity M2D(R)= int 2piR Sig dR
    Rm = np.array([0.003, 0.01, 0.03, 0.1, 0.3])
    md = np.array([integrate.quad(lambda r: 2 * np.pi * r * sig_quad(g, 1.0, rs, r), 0, x, limit=200, epsrel=1e-6)[0] for x in Rm])
    pr(f'2b gNFW g={g} grid mean-in M2D vs direct, rel err @ R=3,10,30,100,300 kpc:', np.array2string(np.interp(Rm, T.RG, mi) / md - 1, precision=1))
# NFW analytic check: gnfw g=1 vs NFW.sigma_t
X = np.array([0.003, 0.03, 0.3, 1.0, 3.0]); pr('2c gNFW(g=1) table vs analytic NFW Sigma rel err:', np.array2string(P.GNFW.sigma_t(X, 1.0) / P.NFW.sigma_t(X) - 1, precision=1))
# M2D of NFW analytic: M2D(R) = 4 pi rho_s rs^3 [ln(x/2) + F(x)]
x = np.array([0.01, 0.1, 0.5, 2.0]); Fx = np.where(x < 1, np.arccosh(1 / np.minimum(x, .999999)) / np.sqrt(1 - np.minimum(x, .999999) ** 2), np.arccos(1 / np.maximum(x, 1.000001)) / np.sqrt(np.maximum(x, 1.000001) ** 2 - 1))
m_nfw = 4 * np.pi * rs ** 3 * (np.log(x / 2) + Fx); Sg = P.NFW.sigma(T.RG, (1.0, rs)); mi = np.interp(x * rs, T.RG, T._mean_in(T.RG, Sg) * np.pi * T.RG ** 2)
pr('2d NFW grid mean-in M2D vs analytic rel err @ x=.01,.1,.5,2:', np.array2string(mi / m_nfw - 1, precision=1))
# 3D mass consistency of from_M200_c for gNFW: M3D(r200)=200 rho_c 4/3 pi r200^3
for g in (0.5, 1.0, 1.43, 1.8):
    p = P.from_M200_c(P.GNFW, 15.0, 4.3, g, 0.2); r200 = (3 * 1e15 / (4 * np.pi * 200 * P.rho_crit(0.2))) ** (1 / 3)
    pr(f'2e from_M200_c g={g}: M3D(r200)/1e15 = {P.GNFW.mass3d(r200, p) / 1e15:.5f}; r_-2/r200*c = {(2 - g) * p[1] * 4.3 / r200:.4f}')

# ---- 3. theta_E independent recompute (own astropy cosmology, own Sigma_crit, own root-find, own Hernquist+NFW integrals)
cos = config.COSMO
def theta_indep(name, logM, c, lmBCG):
    cl = mf.load_cluster(name); z = cl.z; zs = cl.thE[2]
    Dl, Ds, Dls = [cos.angular_diameter_distance(*q).to(u.Mpc).value for q in ((z,), (zs,), (z, zs))] if False else (cos.angular_diameter_distance(z).value, cos.angular_diameter_distance(zs).value, cos.angular_diameter_distance_z1z2(z, zs).value)
    G = 4.30091e-9; cc = 299792.458                     # Mpc km^2 s^-2 Msun^-1 ; km/s
    Sc = cc ** 2 / (4 * np.pi * G) * Ds / (Dl * Dls)       # Msun/Mpc^2
    rhoc = cos.critical_density(z).to(u.Msun / u.Mpc ** 3).value
    r200 = (3 * 10 ** logM / (4 * np.pi * 200 * rhoc)) ** (1 / 3); rs = r200 / c; rhos = 200 * rhoc / 3 * c ** 3 / (np.log(1 + c) - c / (1 + c))
    ph = bcg2.phot().loc[name]; Re = float(np.clip(ph.Re_kpc, 4, 60)) / 1000.; aH = Re / 1.8153; MH = 10 ** (ph.logL_w1 + np.log10(0.6))
    def m2d(R):
        fn = lambda l: rhos / ((np.hypot(R, l) / rs) * (1 + np.hypot(R, l) / rs) ** 2)
        # NFW cylinder mass by analytic formula
        x = R / rs; F = np.arccosh(1 / x) / np.sqrt(1 - x * x) if x < 1 else (np.arccos(1 / x) / np.sqrt(x * x - 1) if x > 1 else 1.0)
        mn = 4 * np.pi * rhos * rs ** 3 * (np.log(x / 2) + F)
        s = R / aH; Xh = np.arccosh(1 / s) / np.sqrt(1 - s * s) if s < 1 else (np.arccos(1 / s) / np.sqrt(s * s - 1) if s > 1 else 1.0)
        return mn + MH * s * s * (1 - Xh) / (s * s - 1)
    f = lambda R: m2d(R) / (np.pi * R * R * Sc) - 1
    Rg = np.geomspace(2e-3, 1.0, 400); v = np.array([f(R) for R in Rg]); j = np.nonzero(v >= 0)[0]
    if len(j) == 0: return np.nan, cl.thE[0]
    j = j[-1]; from scipy.optimize import brentq
    Rr = brentq(f, Rg[j], Rg[j + 1]) if j < len(Rg) - 1 else Rg[j]
    return Rr / Dl * 206264.806, cl.thE[0]
for name, logM, c in (('Abell 383', 14.9, 4.5), ('A2390', 15.2, 4.0), ('Abell 963', 14.9, 5.0)):
    cl = mf.load_cluster(name); lm, aH, sat_b, Hn_ = bcg2.setup(name, cl)
    # pipeline: bcg2.theta_nodes with NFW DM (exact analytic Sigma via profiles), gas/sat zeroed, central M* node
    mod = P.MODELS['nfw']; p = P.from_M200_c(mod, logM, c, None, cl.z); S = mod.sigma(T.RG, p); Sdm = T._mean_in(T.RG, S)
    th = bcg2.theta_nodes(cl, Sdm, np.zeros_like(T.RG), np.zeros_like(T.RG), Hn_, lm, __import__("shear_cat").sigcrit_inv(cl.z, cl.thE[2])[0])
    ti, tobs = theta_indep(name, logM, c, lm)
    pr(f'3 {name}: z={cl.z:.3f} zs={cl.thE[2]} theta_E pipeline(central node, no gas/sat)={th[0, 12]:.3f}" independent={ti:.3f}" ratio={th[0, 12] / ti:.4f}  (observed {tobs}")')
# Sigma_crit / D_ang unit checks
from shear_cat import sigcrit_inv as sci
cl = mf.load_cluster('Abell 383'); Dl = cos.angular_diameter_distance(cl.z).value
pr('3b D_ang(A383) config vs astropy:', f'{T.d_ang(cl.z):.3f} {Dl:.3f}; 1" = {Dl * 4.84814e-6 * 1000:.3f} kpc; Sigcrit_inv pipeline vs own: {sci(cl.z, 2.0)[0]:.4e} vs {1 / (299792.458 ** 2 / (4 * np.pi * 4.30091e-9) * cos.angular_diameter_distance(2.0).value / (Dl * cos.angular_diameter_distance_z1z2(cl.z, 2.0).value)):.4e}')
open(lib.OUT / 'audit_tests.txt', 'w').write('\n'.join(out))
