"""SIDM halo profile: isothermal-Jeans matched to NFW at r1 (Kaplinghat, Tulin & Yu 2016; Robertson+21), with baryon (BCG Hernquist + gas) potential.
Units: Mpc, Msun, km/s. sigma/m in cm^2/g, ages in Gyr.
rho_iso solves  dln(rho)/dr = -G [M_dm(<r)+M_b(<r)] / (sig0^2 r^2),  M_dm' = 4 pi r^2 rho, rho(0)=rho0 (cored), constant sig0.
Matching at r1:  rho_iso(r1)=rho_NFW(r1)  and  M_iso(<r1)=M_NFW(<r1) (DM only); NFW outside r1 (so M200 is unchanged).
r1 defined by  Gamma t_age = 1,  Gamma = rho_NFW(r1) (sigma/m) v_rel,  v_rel = 4 sig0/sqrt(pi)  (sig0 = isothermal 1D dispersion; VREL option).
The family is parametrised by r1; sigma/m_eff = (sigma/m)(t_age/5 Gyr) is the only place sigma/m and age enter."""
import numpy as np
G = 4.30091e-9                      # Mpc (km/s)^2 / Msun
CM2G = 2.0889e-16                   # 1 cm^2/g in Mpc^2/Msun
KMS_GYR = 1.0227e-3                 # Mpc/Gyr per km/s
TREF = 5.0
RC_GAS = 0.01                       # Mpc, gas core (closure is a power law beyond it)
_gx, _gw = np.polynomial.legendre.leggauss(24)

def nfw_rho(r, rho_s, r_s): x = r / r_s; return rho_s / (x * (1 + x) ** 2)
def nfw_m(r, rho_s, r_s): x = r / r_s; return 4 * np.pi * rho_s * r_s ** 3 * (np.log1p(x) - x / (1 + x))

class Baryons:
    """per-point arrays: Mh (Hernquist mass), ah (scale, Mpc), gas closure (ds0 [Msun/Mpc2], R0 [Mpc], s) ; M_b(<r) 3D"""
    def __init__(self, Mh, ah, gas=None):      # gas: (r [Mpc], M_gas(<r) [Msun]) table, or a (ds0, R0, s) power law (unit tests)
        self.Mh = np.asarray(Mh, float); self.ah = np.asarray(ah, float); self.gas = gas
        if gas is not None and len(gas) == 2: self.lr3, self.lm3 = np.log(gas[0]), np.log(gas[1])
        elif gas is not None:
            ds0, R0, s = [np.asarray(x, float) for x in gas]; from scipy.special import gamma as Gm
            Bs = np.sqrt(np.pi) * Gm(s / 2) / Gm((s + 1) / 2); self.gk = 4 * np.pi * ds0 * R0 ** s / ((2 - s) * Bs); self.gs = s
    def M(self, r):
        m = self.Mh * r ** 2 / (r + self.ah) ** 2
        if self.gas is not None and len(self.gas) == 2: m = m + np.exp(np.interp(np.log(r), self.lr3, self.lm3))
        elif self.gas is not None: m = m + self.gk * r ** 3 / (r ** 2 + RC_GAS ** 2) ** ((1 + self.gs) / 2)      # gas: power-law closure with a 10 kpc constant-density core
        return m
NOBARY = Baryons(0.0, 1.0)

def _integrate(lrho0, ls2, r1, bar, n=240, r_in=None, store=False):
    """RK4 in x=ln r from r_in to r1 (per-point). returns lnrho(r1), lnM(r1) [, grid r, lnrho]."""
    r_in = np.minimum(2e-4, 0.02 * r1) if r_in is None else r_in; s2 = np.exp(ls2); lr_in = np.log(r_in); h = (np.log(r1) - lr_in) / n
    u1 = lrho0.copy(); u2 = 4 * np.pi / 3 * np.exp(lrho0) * r_in ** 3
    def f(x, a, m):
        r = np.exp(x); return -G * (m + bar.M(r)) / (s2 * r), 4 * np.pi * r ** 3 * np.exp(a)
    x = lr_in * np.ones_like(u1); r_in_ = r_in; out = [u1.copy()] if store else None; outM = [u2.copy()] if store else None
    for _ in range(n):
        k1 = f(x, u1, u2); k2 = f(x + h / 2, u1 + h / 2 * k1[0], u2 + h / 2 * k1[1]); k3 = f(x + h / 2, u1 + h / 2 * k2[0], u2 + h / 2 * k2[1]); k4 = f(x + h, u1 + h * k3[0], u2 + h * k3[1])
        u1 = u1 + h / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]); u2 = u2 + h / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]); x = x + h
        if store: out.append(u1.copy()); outM.append(u2.copy())
    if store: _integrate.Mtab = np.array(outM)
    return (u1, np.log(np.maximum(u2, 1e-300)), np.array(out)) if store else (u1, np.log(np.maximum(u2, 1e-300)))

def solve_match(rho_s, r_s, r1, bar, guess=None, n=240, tol=1e-7, maxit=40, _depth=0):
    """arrays (B,). returns lrho0, ls2 (ln sig0^2), converged mask"""
    tr = np.log(nfw_rho(r1, rho_s, r_s)); tm = np.log(nfw_m(r1, rho_s, r_s))
    if guess is None:
        rho0 = 2 * nfw_rho(r1, rho_s, r_s); r0 = r1 / 2; p = np.array([np.log(rho0), np.log(4 * np.pi * G * rho0 * r0 ** 2)])
    else: p = np.array(guess, float).copy()
    def F(p): a, b = _integrate(p[0], p[1], r1, bar, n); return np.array([a - tr, b - tm])
    conv = np.zeros(r1.shape, bool); d = 1e-5
    for it in range(maxit):
        R = F(p); err = np.max(np.abs(R), 0); conv = err < tol
        if conv.all(): break
        J11 = (F(p + np.array([d, 0])[:, None] * np.ones_like(p)) - R) / d; J12 = (F(p + np.array([0, d])[:, None] * np.ones_like(p)) - R) / d
        det = J11[0] * J12[1] - J12[0] * J11[1]; det = np.where(np.abs(det) < 1e-12, 1e-12, det)
        dp0 = -(J12[1] * R[0] - J12[0] * R[1]) / det; dp1 = -(-J11[1] * R[0] + J11[0] * R[1]) / det
        step = np.maximum(np.abs(dp0), np.abs(dp1)); sc = np.minimum(1.0, 0.7 / np.maximum(step, 1e-12)); sc = np.where(conv, 0, sc)
        p = p + np.array([dp0 * sc, dp1 * sc])
    R = F(p); conv = np.max(np.abs(R), 0) < 1e-5 * 10
    if not conv.all() and _depth == 0:                       # fallback: retry failed points from alternative starting guesses
        for fr, fd in ((1 / 1.5, 1.0), (1 / 3., 2.0), (1 / 1.2, 0.7), (1 / 5., 4.0)):
            bad = ~conv
            if not bad.any(): break
            sub = lambda x: x[bad] if np.ndim(x) else x
            rho1 = nfw_rho(r1, rho_s, r_s); r1_ = np.broadcast_to(r1, rho_s.shape)[bad]
            g0 = np.array([np.log(fd * 2 * rho1[bad]), np.log(4 * np.pi * G * fd * 2 * rho1[bad] * (r1_ * fr) ** 2)])
            bsub = Baryons(sub(bar.Mh) * np.ones(bad.sum()), sub(bar.ah) * np.ones(bad.sum()), None if bar.gas is None else tuple(np.broadcast_to(np.asarray(x, float), rho_s.shape)[bad] for x in bar.gas)) if np.ndim(bar.Mh) else bar
            a2, b2, c2 = solve_match(rho_s[bad], r_s[bad], r1_, bsub, g0, n, tol, maxit, 1)
            idx = np.nonzero(bad)[0][c2]; p = p.copy(); p[0, idx] = a2[c2]; p[1, idx] = b2[c2]; conv[idx] = True
    return p[0], p[1], conv

def sigma_m_eff(rho_s, r_s, r1, ls2, vrel_fac=4 / np.sqrt(np.pi)):
    """sigma/m [cm2/g] x (t_age/5Gyr)  such that Gamma(r1) t = 1 with t = TREF"""
    sig0 = np.exp(0.5 * ls2); rate = nfw_rho(r1, rho_s, r_s) * vrel_fac * sig0 * KMS_GYR     # Msun/Mpc3 * Mpc/Gyr = Msun/(Mpc2 Gyr)
    return 1.0 / (rate * TREF) / CM2G

def delta_sigma(Rg, rho_s, r_s, r1, lrho_tab, n=240):
    """Projected Delta Sigma (Msun/Mpc2) = Sigma_SIDM - Sigma_NFW on Rg for ONE point from its stored ln rho(x) table (n+1,); compact support r<r1."""
    r_in = min(2e-4, 0.02 * r1); lr = np.linspace(np.log(r_in), np.log(r1), n + 1); r = np.exp(lr); drho = np.exp(lrho_tab) - nfw_rho(r, rho_s, r_s)
    out = np.zeros(len(Rg)); ok = Rg < r1 * 0.9999
    if not ok.any(): return out
    R = Rg[ok]; L = np.sqrt(r1 ** 2 - R ** 2); l = 0.5 * L[:, None] * (_gx[None] + 1); rr = np.sqrt(R[:, None] ** 2 + l ** 2)
    v = np.interp(np.log(rr), lr, drho); out[ok] = 2 * (0.5 * L * (v * _gw[None]).sum(1)); return out
