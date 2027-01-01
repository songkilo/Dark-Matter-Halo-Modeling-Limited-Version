"""X-ray HSE data vectors + model total-mass grids for the joint WL+SL+HSE fit. Units Mpc, Msun, keV.
Data: beta-model gas fit (outputs/xray/gas_fits.csv) + global T x universal T(r/r500) shape -> M_HSE(r_j) (MC over beta, rc [corr 0.8], T) -> mean/cov of ln M_HSE.
Model: ln[M_DM(<r_j; cell) + M_gas(<r_j) + M_BCG(<r_j)] per hierarchical grid cell (M200, c_-2, shape)."""
import sys, pathlib, warnings, zlib; warnings.filterwarnings('ignore')
HERE = pathlib.Path(__file__).parent; ROOT = HERE.parents[2]
for p in (ROOT, ROOT / 'scripts', ROOT / 'scripts/xray', ROOT / 'scripts/analysis/wlsl', ROOT / 'scripts/analysis/wlsl_multi', ROOT / 'scripts/mainfit'): sys.path.insert(0, str(p))
import numpy as np, pandas as pd, config, mf, lib, hse_mass as HM
from lib import P
OUTD = ROOT / 'outputs/analysis/wlsl_hse'; CAC = OUTD / 'cache'; CAC.mkdir(parents=True, exist_ok=True)
RADII = np.array([60, 100, 150, 225, 340, 510, 760]) / 1000.      # Mpc
K_HSE = HM.K                                                        # Msun/Mpc per keV
RELAXED = ['A383', 'A963', 'A1201', 'A2390', 'A1689', 'M1206', 'M1423']  # K0 < 100 keV cm^2 (coolcore/k0_match.csv) -> Abell 383/963/1201/2390/1689, MACS1206, MACS1423
RELAXED_KEYS = {config._norm(n) for n in ['Abell 383', 'Abell 963', 'Abell 1201', 'A2390', 'Abell 1689', 'MACSJ 1206', 'MACSJ1423.8+2404']}
MERGER_KEYS = {config._norm(n) for n in ['Abell2744', 'Abell 370', 'MACSJ0717', 'MACS J0416.1-2403', 'MACSJ1149', 'A2218', 'Abell0773', 'Abell868', 'A209', 'MACSJ0647b']}
SIG_MOD, SIG_MOD_POOR, CASH_POOR = 0.15, 0.30, 2.5                  # fractional model error on M_HSE per radius (beta-model adequacy), larger for poor single-beta fits
NT_A, NT_N = 0.18, 0.8                                              # Nelson+14 / Shi&Komatsu non-thermal fraction f_nt = A (r/r500)^n

def tshape(x, kind):
    x = np.asarray(x, float); xs = np.sqrt(x ** 2 + 0.05 ** 2)
    if kind == 'iso': return np.ones_like(x)
    t = np.clip(1.19 - 0.84 * xs, 0.3, None)                         # outer decline (Leccardi&Molendi08-like)
    if kind == 'vik': t = t * (0.6 + (x / 0.08) ** 1.5) / (1 + (x / 0.08) ** 1.5)   # + cool-core drop (Vikhlinin06-like, Tmin/T0=0.6, r_cool=0.08 r500)
    return t
def tnorm(kind, rc, beta, r500):
    lr = np.linspace(np.log(0.15 * r500), np.log(0.6 * r500), 60); r = np.exp(lr); n2 = (1 + (r / rc) ** 2) ** (-3 * beta); w = n2 * r ** 3
    return np.sum(w * tshape(r / r500, kind)) / np.sum(w)
def nt_factor(r, r500):
    f = lambda x: 1 - NT_A * x ** NT_N
    return f(np.asarray(r) / r500) / f(1.0)

def inventory(core=0):
    g = pd.read_csv(config.XRAY_OUT / 'gas_fits.csv'); g = g[g.core_excised == (0 if core == 0 else 50)].copy(); g['k'] = g.name.map(config._norm)
    h = pd.read_csv(config.XRAY_OUT / 'hse_masses.csv'); h['k'] = h.name.map(config._norm)
    k0 = pd.read_csv(ROOT / 'outputs/analysis/coolcore/k0_match.csv'); k0['k'] = k0.name.map(config._norm)
    t = pd.read_csv(mf.OUT / 'sample.csv'); t['k'] = t.cluster.map(config._norm)
    m = t.merge(g[['k', 'z', 'n_e0', 'n_e0_err', 'rc_kpc', 'rc_kpc_err', 'beta', 'beta_err', 'cash_per_dof', 'rmax_kpc', 'net_counts', 'flags']].rename(columns={'flags': 'xflags'}), on='k', how='left')
    m = m.merge(h[['k', 'T_keV', 'T_err_keV', 'T_source', 'r500_Mpc', 'prior_edge']], on='k', how='left').merge(k0[['k', 'K0']], on='k', how='left')
    m['has_x'] = m.beta.notna() & m.T_keV.notna() & (m.prior_edge == 0) & (m.beta < 1.2)
    m['poor'] = m.cash_per_dof > CASH_POOR; m['relaxed'] = m.k.isin(RELAXED_KEYS); m['merger'] = m.k.isin(MERGER_KEYS)
    return m

def build_data(row, kind='dec', radii=RADII, nmc=3000, seed=0, corr=0.8, sigmod=None):
    """returns dict(d [nr], C [nr,nr]) of ln M_HSE at radii."""
    rng = np.random.default_rng(seed + zlib.crc32(row.k.encode()) % 1000); r500 = float(row.r500_Mpc) if np.isfinite(row.r500_Mpc) else 1.0
    z1, z2 = rng.standard_normal(nmc), rng.standard_normal(nmc); zb = corr * z1 + np.sqrt(1 - corr ** 2) * z2
    rc = row.rc_kpc / 1e3 * np.exp(z1 * row.rc_kpc_err / row.rc_kpc); beta = row.beta * np.exp(zb * row.beta_err / row.beta)
    T = row.T_keV * np.exp(rng.standard_normal(nmc) * row.T_err_keV / row.T_keV)
    r = np.asarray(radii); s = tshape(r[None] / r500, kind); eps = 1e-3
    ds = (np.log(tshape(r[None] * np.exp(eps) / r500, kind)) - np.log(tshape(r[None] * np.exp(-eps) / r500, kind))) / (2 * eps)
    nrm = np.array([tnorm(kind, a, b, r500) for a, b in zip(rc[:200], beta[:200])]).mean()
    x2 = (r[None] / rc[:, None]) ** 2; M = K_HSE * T[:, None] * (s / nrm) * r[None] * (3 * beta[:, None] * x2 / (1 + x2) - ds)
    lM = np.log(np.clip(M, 1e10, None)); d = lM.mean(0); C = np.cov(lM.T)
    sm = sigmod if sigmod is not None else (SIG_MOD_POOR if row.poor else SIG_MOD)
    return dict(d=d, C=C + np.eye(len(r)) * sm ** 2, r500=r500)

def baryons(name, row, radii=RADII):
    """gas (components_*_v2.json profile) + Hernquist BCG (bcg2.setup M*, Re) enclosed 3D mass [Msun] at radii."""
    import bcg2
    cl = mf.load_cluster(name); lm, a, _, _ = bcg2.setup(name, cl)
    mg = np.interp(np.asarray(radii), *cl.gas_m3)      # same gas profile as every other model
    mb = 10 ** lm * radii ** 2 / (radii + a) ** 2
    return mg + mb

def model_grid(name, model, z, mbar, radii=RADII):
    """ln total enclosed mass on the hierarchical grid: [nM, ny, ns, nr] (NaN where profile fails)."""
    mod = P.MODELS[model]; yk = mf.YKIND[model]; gy = mf.GY[yk]; gs = mf.GS.get(model, [None]); out = np.full((len(mf.GM), len(gy), len(gs), len(radii)), np.nan)
    for i, M in enumerate(mf.GM):
        r200 = (3 * 10 ** M / (4 * np.pi * 200 * P.rho_crit(z))) ** (1 / 3)
        for j, y in enumerate(gy):
            for k, s in enumerate(gs):
                c = 10 ** y if yk == 'c' else r200 / (10 ** y * mod.k(s))
                try:
                    p = P.from_M200_c(mod, M, c, s, z); m = mod.mass3d(radii, p)
                except Exception: continue
                if np.all(np.isfinite(m)) and np.all(m > 0): out[i, j, k] = np.log(m + mbar)
    return out
