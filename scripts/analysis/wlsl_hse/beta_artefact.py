"""Does single-beta HSE of an NFW halo reproduce M_NFW(<r)?  Polytropic gas (Gamma=1.2) in NFW potential -> n(r), T(r); fit single beta to n^2-weighted emission over 20-1000 kpc (as an SB fit would);
M_HSE from the beta fit with the 'dec' universal T shape and emission-weighted T normalisation (what hse_lib does). Prints M_HSE/M_true at the HSE radii. python beta_artefact.py"""
import numpy as np, hse_lib as H
from scipy.optimize import least_squares
from lib import P
G = 4.30091e-9 * 1e0   # Mpc (km/s)^2 / Msun
KEVMP = 1.60218e-16 / (0.6 * 1.67262e-27) / 1e6   # (km/s)^2 per keV
def run(M200, c, z=0.3, Gam=1.2, rmin=0.02, rmax=1.0, fT=0.4, r500=None):
    rho = P.rho_crit(z); r200 = (3 * M200 / (4 * np.pi * 200 * rho)) ** (1 / 3); rs = r200 / c; ms = np.log1p(c) - c / (1 + c); r = np.geomspace(2e-3, 3, 400); x = r / rs
    f = 1 - np.log1p(x) / x; fc = 1 - np.log1p(c) / c; T = (1 - (1 - fT) * f / fc)           # T/T0 with T(r200)=fT T0
    T0 = (Gam - 1) / Gam * 0 + 1.0
    # scale: T0 from HSE normalisation: kT0 (Gam/(Gam-1)) (1-fT)/(fc) / (mu mp) = Phi-drop to r200 = G M200/ (rs ms) * fc
    Tdrop_kev = G * M200 / (rs * ms) * fc / KEVMP                                             # keV-equivalent of potential drop (mu m_p units)
    kT0 = Tdrop_kev * (Gam - 1) / Gam / (1 - fT); n = T ** (1 / (Gam - 1))
    # emission-weighted over 0.15-0.6 r500 (approx r500 ~ 0.65 r200)
    r5 = r500 if r500 else 0.65 * r200; w = (n ** 2 * r ** 3) * ((r > 0.15 * r5) & (r < 0.6 * r5)); Tx = kT0 * np.sum(w * T) / np.sum(w)
    sel = (r > rmin) & (r < rmax); lr = np.log(r[sel]); sb = np.array([np.trapezoid(n[sel][(r[sel] >= R)] ** 2 * 1, r[sel][(r[sel] >= R)]) for R in r[sel][:-1]])
    # Abel projection of n^2 (beta-model projected SB ~ (1+(R/rc)^2)^(-3 beta+1/2)); fit projected
    Rs = np.geomspace(rmin, rmax * 0.9, 40); S = np.array([2 * np.trapezoid(n ** 2 * r / np.sqrt(np.clip(r ** 2 - R ** 2, 1e-12, None)) * (r > R), r) for R in Rs])
    res = least_squares(lambda p: np.log(p[0]) - (3 * p[2] - .5) * np.log1p((Rs / p[1]) ** 2) - np.log(S), [S[0], 0.1, 0.6], bounds=([0, 0.005, 0.2], [np.inf, 1.0, 1.5])); _, rc, beta = res.x
    rr = H.RADII; Mt = 4 * np.pi * (G * 0 + 1) * 0 + M200 * (np.log1p(rr / rs) - rr / (rr + rs)) / ms
    out = {}
    for kind in ('iso', 'dec', 'vik'):
        s = H.tshape(rr / r5, kind); eps = 1e-3; ds = (np.log(H.tshape(rr * np.exp(eps) / r5, kind)) - np.log(H.tshape(rr * np.exp(-eps) / r5, kind))) / (2 * eps); nrm = H.tnorm(kind, rc, beta, r5)
        x2 = (rr / rc) ** 2; M = H.K_HSE * Tx * (s / nrm) * rr * (3 * beta * x2 / (1 + x2) - ds); out[kind] = M / Mt
    run.Mt = Mt; return rs, rc, beta, Tx, out
if __name__ == '__main__':
    for M200, c in ((1e15, 3.0), (1e15, 5.0), (1e15, 8.0), (5e14, 4.0), (2e15, 3.0)):
        rs, rc, beta, Tx, o = run(M200, c); print(f'M200={M200:.0e} c={c} rs={rs*1e3:.0f} kpc  beta fit rc={rc*1e3:.0f} kpc beta={beta:.2f} Tx={Tx:.1f} keV | M_HSE/M_true at', (H.RADII * 1e3).astype(int).tolist()); [print('   ', k, np.round(v, 2).tolist()) for k, v in o.items()]
