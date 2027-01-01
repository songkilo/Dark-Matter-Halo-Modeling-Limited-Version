"""ACCEPT (Cavagnolo+09) deprojected n_e(r), projected T(r) profiles -> data for the T(r) forward model. Radii Mpc, n_e cm^-3, T keV (header checked)."""
import sys, pathlib, warnings; warnings.filterwarnings('ignore')
HERE = pathlib.Path(__file__).parent; ROOT = HERE.parents[2]
for p in (ROOT, ROOT / 'scripts', ROOT / 'scripts/xray', ROOT / 'scripts/analysis/wlsl', ROOT / 'scripts/analysis/wlsl_multi', ROOT / 'scripts/mainfit', HERE): sys.path.insert(0, str(p))
import numpy as np, pandas as pd, config, mf
import hse_lib as H
OUTD = ROOT / 'outputs/analysis/wlsl_hse'; import os; SALP = os.environ.get('SALP') == '1'   # Salpeter-IMF variant: BCG mass +DSAL dex, separate cube cache (baseline untouched)
CAC = OUTD / ('cache_salp' if SALP else 'cache'); CAC.mkdir(exist_ok=True)
F = ROOT / 'DM_external/xray_profiles/all_profiles.dat.txt'
MAP = {'A209': 'ABELL_0209', 'A2218': 'ABELL_2218', 'A2390': 'ABELL_2390', 'Abell 1201': 'ABELL_1201', 'Abell 1689': 'ABELL_1689', 'Abell 963': 'ABELL_0963', 'Abell0773': 'ABELL_0773', 'Abell2744': 'ABELL_2744',
       'Abell 383': 'ABELL_0383', 'MACSJ 1206': 'MACS_J1206.2-0847', 'MACSJ0717': 'MACS_J0717.5+3745', 'MACSJ1149': 'MACS_J1149.5+2223', 'MACSJ0647b': 'RX_J0647.7+7015', 'MACSJ1423.8+2404': 'RX_J1423.8+2404',
       'CL0016+1609': 'MS_0016.9+1609', 'A1758': 'ABELL_1758', 'A2034': 'ABELL_2034', 'A2142': 'ABELL_2142', 'MACSJ1621.3+3810': 'MACS_J1621.3+3810', 'Abell 370': 'ABELL_0370', 'MACSJ0454.1-0300': 'MS_0451.6-0305'}   # last two (MACS J0454 = MS 0451)
NG_NE = 1.17 / 0.6                                              # n_gas = 1.95 n_e
CL90 = 1.6449                                                   # Cavagnolo+09 Sec. 1: "All quoted uncertainties are 90% confidence" -> 1 sigma
HW = 0.4                                                        # half-width in ln r of the n_e smoothing window
def load_raw():
    """table as published: flat LCDM H0=70, Om=0.3; every error at 90% confidence; n_e and T(r) not smoothed. Only for the gas mass in dm_isolation/components.py (the cosmology changes total masses there by < 1%)"""
    return pd.read_csv(F, sep=r'\s+', skiprows=2, header=None, usecols=range(15), names='Name Rin Rout nel neerr Ki Kf Ke Pi Pf Pe Mg Me Tx Txe'.split())
def smooth_ne(r, ne, e, hw=HW):
    """local quadratic fit of ln n_e in ln r (tricube window, half-width hw, at least 7 bins, weights 1/e^2). Returns n_e and its fractional 1 sigma error; the error grows by sqrt(chi2/dof) where the local fit is poor"""
    x, y, s = np.log(r), np.log(ne), np.clip(e / ne, 1e-3, None); n = len(x); f = np.empty(n); g = np.empty(n); m = min(7, n)
    for i in range(n):
        h = max(hw, np.sort(abs(x - x[i]))[m - 1] * 1.01); k = np.clip(1 - (abs(x - x[i]) / h) ** 3, 0, None) ** 3; u = k > 0; X = np.vander(x[u] - x[i], 3); w = k[u] / s[u] ** 2
        L = np.linalg.solve(X.T @ (w[:, None] * X), X.T * w); c = L @ y[u]; f[i] = c[2]; q = k[u] * ((y[u] - X @ c) / s[u]) ** 2; g[i] = np.sqrt((L[2] ** 2 * s[u] ** 2).sum() * max(1.0, q.sum() / max(k[u].sum() - 3, 1.0)))
    return np.exp(f), g
_D = {}
def load(ne='smooth'):
    """ACCEPT table for the T(r) likelihood, clusters of MAP: radii in the paper's cosmology (fixed angle), n_e propto D^-1/2 and smoothed, 1 sigma errors, and
    Txe^2 = (T error)^2 + (T x n_e error)^2, because the model temperature is P(r)/n_e(r). ne='raw' keeps the tabulated n_e and puts its full bin error in Txe (check)."""
    ne = __import__('os').environ.get('NE_MODE', ne)
    if ne in _D: return _D[ne].copy()
    from astropy.cosmology import FlatLambdaCDM
    d = load_raw(); d = d[d.Name.isin(MAP.values())].copy(); C70 = FlatLambdaCDM(H0=70, Om0=0.3); d['ok'] = False; d['an'] = -1
    for a in MAP.values():                                      # raw table: an = annulus number at the bin nearest to each centre, -1 elsewhere (interpolated T); bins outside the first / last centre are extrapolated
        g = d[(d.Name == a) & (d.nel > 0)].assign(rc=lambda q: 0.5 * (q.Rin + q.Rout)).sort_values('rc'); x = g.rc.values; T, E = g.Tx.values, g.Txe.values; m = annuli(x, T, E); ok = (x >= m[0] - 1e-9) & (x <= m[-1] + 1e-9) & (E > 0); d.loc[g.index, 'ok'] = ok
        q = x <= m[1] + 1e-9; flat = q.any() and np.ptp(T[q]) < 1e-3 * T[0] and np.ptp(E[q]) < 1e-3 * E[0]          # T held constant inside the first centre (not extrapolated): the first kink IS the first centre, m1/2 would repeat it
        for k, c in enumerate(m[1:] if flat else m): j = np.argmin(np.where(ok, abs(x - c), np.inf)); d.loc[g.index[j], 'an'] = k
    d['neerr'] = d.neerr / CL90; d['Txe'] = d.Txe / CL90
    for c, a in MAP.items():
        z = mf.load_cluster(c).z; k = float(config.COSMO.angular_diameter_distance(z) / C70.angular_diameter_distance(z)); I = d.index[(d.Name == a)]; d.loc[I, ['Rin', 'Rout']] *= k; d.loc[I, ['nel', 'neerr']] *= k ** -0.5
        g = d.loc[I]; g = g[(g.nel > 0) & (g.neerr > 0)].assign(rc=lambda q: 0.5 * (q.Rin + q.Rout)).sort_values('rc'); fe = (g.neerr / g.nel).values
        if ne == 'smooth': v, fe = smooth_ne(g.rc.values, g.nel.values, g.neerr.values); d.loc[g.index, 'nel'] = v; d.loc[g.index, 'neerr'] = v * fe
        d.loc[g.index, 'Txe'] = np.hypot(d.Txe[g.index], d.Tx[g.index] * fe)
    _D[ne] = d; return d.copy()
def prof(d, acc, rmin=0.05, rmax=None):
    p = d[d.Name == acc].copy(); p['rc'] = 0.5 * (p.Rin + p.Rout); p = p[(p.nel > 0) & (p.Tx > 0) & (p.Txe > 0) & (p.neerr > 0) & (p.ok | (rmin == 0))].sort_values('rc')      # ok: measured, not extrapolated T; rmin=0 (figures of n_e only) keeps every bin
    p = p[(p.rc >= rmin) & ((p.rc <= rmax) if rmax else True)]; return p
def annuli(r, T, E, tol=4e-4):
    """Centres of the spectral annuli, recovered from the table.  Cavagnolo+09 Sec. 3.4: T(r) of the wide annuli (>= 2500 counts) is put on the n_e grid with IDL interpol, so T and its error are both straight
    lines between two annulus centres and have a kink AT each centre; outside the first and last centre interpol EXTRAPOLATES (T errors even become negative in Abell 370).
    Finds the smallest number of straight segments (dynamic programming); two segments meet either between two grid points, if the lines of T and of E cross there at the same radius, or at a grid point.
    The first and last centres leave no kink: first centre <= m1/2 (disc 0..R1, R1 < m1), last centre >= 2 m_K - m_(K-1) (annuli do not get narrower outwards); these two limits are used."""
    n = len(r); tl = tol * np.median(T); st = np.zeros((n, n), bool)
    for i in range(n - 1):
        for j in range(i + 1, n):
            L = lambda y: abs(y[i] + (y[j] - y[i]) * (r[i:j + 1] - r[i]) / (r[j] - r[i]) - y[i:j + 1]).max()
            if L(T) > tl or L(E) > tl: break
            st[i, j] = True
    def cross(i, j, k):                                         # lines through segments [..i,j] and [j+1..k]: common crossing radius in the gap, else None
        a, b, q = r[j], r[j + 1], []; h = b - a
        for y in (T, E):
            s1, s2 = (y[j] - y[i]) / (r[j] - r[i]), (y[k] - y[j + 1]) / (r[k] - r[j + 1])
            if abs(s1 - s2) * h < 5 * tl: continue
            q.append((y[j + 1] - y[j] + s1 * a - s2 * b) / (s1 - s2))
        if not q or min(q) < a - 0.1 * h or max(q) > b + 0.1 * h or max(q) - min(q) > 0.15 * h: return None
        return float(np.mean(q))
    best = {(i, j): ((1, 0), None, None) for i in range(1) for j in range(1, n) if st[0, j]}   # state = last segment; cost = (segments, joints on grid points)
    for i in range(1, n - 1):
        for j in range(i + 1, n):
            if not st[i, j]: continue
            for h in range(i):
                for e in (i - 1, i):
                    if (h, e) not in best or e <= h: continue
                    x = r[i] if e == i else cross(h, e, j)
                    if x is None: continue
                    c = (best[h, e][0][0] + 1, best[h, e][0][1] + (e == i))
                    if (i, j) not in best or c < best[i, j][0]: best[i, j] = (c, (h, e), x)
    k = min((q for q in best if q[1] == n - 1), key=lambda q: best[q][0]); m = []
    while k is not None: c, pk, x = best[k]; m += [x] if x is not None else []; k = pk
    m = np.array(m[::-1]); return np.concatenate([[m[0] / 2], m, [2 * m[-1] - (m[-2] if len(m) > 1 else m[0] / 2)]])
def thin(d, sel):
    """selected bins -> one bin per spectral annulus (the one nearest to its centre; an annulus centred outside the selected range is not used). TBINS=all: every bin (check only)"""
    sel = np.asarray(sel, bool)
    if __import__('os').environ.get('TBINS') == 'all': return sel
    return sel & (np.asarray(d['an']) >= 0)
def build(p, sigmod=0.08, nT=3, sout=0.5, ntw=None):
    """data for the T(r) forward model. T_i = v_i T_out + f G_i + noise, v_i = n_e(r_N)/n_e(r_i), T_out = gas T at the outermost retained bin ~ N(Tg, (sout Tg)^2)
    marginalised analytically (Tg = mean of the last nT bins); noise C = diag(Te^2) + sigmod^2 T T^T (0.5+0.5 I) (correlated model/projection error 8%).
    returns r, a = T - Tg v, Ci (inverse of C + (sout Tg)^2 v v^T), logdet-const, Mat [n,n] with G = Mat @ M_tot(<r_j) (keV per Msun)"""
    r, ne, T, Te = p.rc.values, p.nel.values, p.Tx.values, p.Txe.values; n = len(r); v = ne[-1] / ne
    if ntw is not None: v = v * ntw / ntw[-1]                  # non-thermal: P_th,i = (1-f_nt,i) P_tot,i -> T_out term scales by w_i/w_N (G rows scaled by w_i in res_fit)
    Tg = float(np.average(T[-nT:], weights=1 / Te[-nT:] ** 2))
    C = np.diag(Te ** 2) + sigmod ** 2 * np.outer(T, T) * (0.5 + 0.5 * np.eye(n)) + (sout * Tg) ** 2 * np.outer(v, v)
    ng = NG_NE * ne; dr = np.concatenate([np.diff(r), [0.0]]); Mat = np.zeros((n, n))
    for i in range(n):
        for j in range(i, n):
            tw = 0.5 * dr[i] if j == i else 0.5 * (dr[j - 1] + dr[j]); Mat[i, j] = tw * ng[j] / (H.K_HSE * r[j] ** 2 * ng[i] / NG_NE) if False else tw * ng[j] / (H.K_HSE * r[j] ** 2) / (ng[i])
    return dict(r=r, ne=ne, T=T, an=p.an.values, Te=Te, v=v, Tg=Tg, a=T - Tg * v, C=C, Ci=np.linalg.inv(C), c0=-0.5 * np.linalg.slogdet(C)[1] - 0.5 * n * np.log(2 * np.pi), Mat=Mat)
def r200m(name, z):
    """R200m [Mpc] from the inventory r500c (Diemer19 c-M to convert); used only for the fixed-shape Nelson+14 f_nt(r)."""
    from colossus.cosmology import cosmology; from colossus.halo import mass_adv, mass_so
    cosmology.setCosmology('planck18'); h = cosmology.getCurrent().H0 / 100
    r500 = float(H.inventory().set_index('cluster').r500_Mpc.get(name, np.nan))
    if np.isfinite(r500): M0, d0 = mass_so.R_to_M(r500 * 1e3 * h * (1 + z), z, '500c'), '500c'
    else:                                                          # no X-ray r500 (CL0016): WL reference M200c (DM) / (1 - 0.12)
        import json; M0, d0 = 10 ** json.load(open(H.ROOT / f'outputs/dm_isolation/components_{mf.F(name)}_v2.json'))['logM200_dm_ref'] / 0.88 * h, '200c'
    M, R, c = mass_adv.changeMassDefinitionCModel(M0, z, d0, '200m', c_model='diemer19'); return R / h / (1 + z) / 1e3
NT14 = (0.452, 0.841, 1.628)                                     # Nelson, Lau & Nagai 2014 (ApJ 792, 25) eq. 7 fit: f_nt = 1 - A{1 + exp[-(r/(B r200m))^gamma]}
def fnt14(r, r200m, A=NT14[0], B=NT14[1], g=NT14[2]):
    return 1 - A * (1 + np.exp(-(np.asarray(r) / (B * r200m)) ** g))
def mgas(r, ne):
    """enclosed gas mass at bin centres (mu_e=1.17), shells between bin midpoints, uniform core below first midpoint"""
    import hse_mass as HM
    e = np.concatenate([[0.0], 0.5 * (r[1:] + r[:-1]), [r[-1]]]); dv = 4 / 3 * np.pi * (e[1:] ** 3 - e[:-1] ** 3); sh = 1.17 * HM.MPCM3 * ne * dv
    cum = np.cumsum(sh); return cum - 0.5 * sh
def baryons(name, p, d):
    """gas + BCG mass inside r: the same gas profile (components_*_v2.json) as the lensing and SIDM models. ACCEPT n_e only enters through its gradient (the ACCEPT normalisation of MS 0451.6-0305 is ~3.5x too low)."""
    import bcg2
    cl = mf.load_cluster(name); lm, a, _, _ = bcg2.setup(name, cl); r = d['r']; return np.interp(r, *cl.gas_m3) + 10 ** (lm + (bcg2.DSAL if SALP else 0.0)) * r ** 2 / (r + a) ** 2
