"""BCG-treatment stress test of the WL+SL DM-profile fits (gNFW gamma + all 5 models). No shared mutable state (reads bcg_phot.csv directly).
python bcg_stress.py pre [model...]           per (cluster, model): theta_E grids for ALL BCG variants in one pass -> cache_bs/
python bcg_stress.py fit model:variant ...    2 chains each (emcee) + PSIS-LOO -> bcg_stress_fits/{model}__{variant}.npz/.json
python bcg_stress.py slope                    total-density slopes from gNFW posteriors
python bcg_stress.py report                   -> outputs/analysis/wlsl/bcg_stress_tables.txt
Variants: hern (base, 0.2 dex M* scatter) | ml (free pop. log M/L offset, +-0.5 dex flat, 0.15 dex scatter) | sers4 dpie1 dpie3 jaffe (shape, same M*, same projected half-mass R_e)
 icl_{k}_{f} (extra Sersic n=4 with R_e*k, mass f*M_bcg) | mis{5,10,20} (BCG offset from lens centre in kpc)."""
import sys, json, warnings; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent)); warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lib, mf
from lib import T, P, GM, GY, GS, YKIND
from scipy.special import gammainc, logsumexp
from scipy.optimize import brentq
import shear_model as SM
from shear_cat import sigcrit_inv
ML_W1, R50 = 0.6, 0.05
OFFS = np.linspace(-0.5, 0.5, 9); SIG_ML = 0.15
GH, GW = np.polynomial.hermite_e.hermegauss(5); GW = GW / GW.sum()
CB = lib.OUT / f'cache_bs{lib.SLC}'; FD = lib.OUT / f'bcg_stress_fits{lib.SLC}'; CB.mkdir(exist_ok=True); FD.mkdir(exist_ok=True)
SHAPES = ['sers4', 'dpie1', 'dpie3', 'jaffe']; ICL = ['icl_3_0.5', 'icl_3_1', 'icl_5_0.5', 'icl_5_1']; MIS = ['mis5', 'mis10', 'mis20']
ALLV = ['hern', 'ml'] + SHAPES + ICL + MIS
_XG, _WG = np.polynomial.legendre.leggauss(160); _XG, _WG = (_XG + 1) / 2, _WG / 2

# ---- unit-mass cumulative projected mass fractions Mcyl(R)/Mtot (R in Mpc) ----
def f_sersic(R, Re, n=4.0): b = 2 * n - 1 / 3 + 0.009876 / n; return gammainc(2 * n, b * (R / Re) ** (1 / n))
def f_dpie(R, rc, rcut): return (np.sqrt(rc ** 2 + R ** 2) - rc - np.sqrt(rcut ** 2 + R ** 2) + rcut) / (rcut - rc)
def f_hern(R, a):                      # via analytic Sigma (as bcg2)
    S = SM.hernquist_sigma(T.RG, 1.0, a); return T._mean_in(T.RG, S) * np.pi * T.RG ** 2
def f_jaffe(R, a):
    R = np.asarray(R, float); u = _XG[None]; r = R[:, None] / u
    I = (_WG[None] * (1 - np.sqrt(1 - u ** 2)) / u ** 2 * R[:, None] / (r + a) ** 2).sum(1)
    return R / (R + a) + a * I
def solve_half(f, lo, hi): return brentq(lambda s: f(s) - 0.5, lo, hi)
def unit_mean(F): return F / (np.pi * T.RG ** 2)           # mean Sigma(<R) for unit mass
def mean_off(a, d):                                        # Hernquist azimuthally averaged about a centre offset d (Mpc), unit mass
    ph = np.linspace(0, np.pi, 91)[None]; Rg = np.sqrt(T.RG[:, None] ** 2 + d ** 2 - 2 * T.RG[:, None] * d * np.cos(ph))
    S = SM.hernquist_sigma(Rg.ravel(), 1.0, a).reshape(Rg.shape); w = np.ones(91); w[[0, -1]] = 0.5
    return T._mean_in(T.RG, (S * w).sum(1) / w.sum())
def variants(name, Re_kpc, a):
    """-> dict variant -> (Umat [nnode,nRG] unit-mass mean Sigma per node *without* mass, mass_scale_dex [nnode]) ; node mass = 10^(lm + dex)."""
    Re = Re_kpc / 1000.; RG = T.RG; Uh = unit_mean(f_hern(RG, a)); out = {}
    x5 = SIG_M * GH; dex5 = x5
    out['hern'] = (np.tile(Uh, (5, 1)), dex5)
    out['ml'] = (np.tile(Uh, (45, 1)), np.array([o + SIG_ML * x for o in OFFS for x in GH]))
    Us = unit_mean(f_sersic(RG, Re)); out['sers4'] = (np.tile(Us, (5, 1)), dex5)
    rc = 0.0005; rcut1 = solve_half(lambda s: f_dpie(Re, rc, s), 1.01 * rc, 50 * Re)
    out['dpie1'] = (np.tile(unit_mean(f_dpie(RG, rc, rcut1)), (5, 1)), dex5); out['dpie3'] = (np.tile(unit_mean(f_dpie(RG, rc, 3 * Re)), (5, 1)), dex5)
    aj = Re / solve_half(lambda s: float(f_jaffe(np.array([s]), 1.0)[0]), 1e-3, 50) ; out['jaffe'] = (np.tile(unit_mean(f_jaffe(RG, aj)), (5, 1)), dex5)
    for k in (3, 5):
        for f in (0.5, 1):
            out[f'icl_{k}_{f:g}'] = (np.tile(Uh + f * unit_mean(f_sersic(RG, k * Re)), (5, 1)), dex5)
    for d in (5, 10, 20): out[f'mis{d}'] = (np.tile(mean_off(a, d / 1000.), (5, 1)), dex5)
    return out
SIG_M = 0.20

def setup(name, cl):
    d = pd.read_csv(lib.OUT / 'bcg_phot.csv').set_index('cluster').loc[name]; lm = d.logL_w1 + np.log10(ML_W1)
    Re_kpc = float(np.clip(d.Re_kpc if np.isfinite(d.Re_kpc) else 20., 4., 60.)); a = Re_kpc / 1000. / 1.8153
    import mf as _mf
    c = json.load(open(lib.ROOT / 'outputs/dm_isolation' / f'components_{_mf.F(name)}_v2.json')); lM = c['logM200_dm_ref']
    ls = SM.shmr(lM)[1]; r200 = SM.r200_of(lM, cl.z); rs = r200 / SM.C_SAT
    rho_s = 10 ** ls / (4 * np.pi * rs ** 3 * SM._m_nfw(SM.m500_of(lM)[1] * SM.C_SAT))
    Ssat = SM.nfw_sigma_lens(T.RG, rho_s, rs); Msat = np.concatenate([[0], np.cumsum(0.5 * (T.RG[1:] * Ssat[1:] + T.RG[:-1] * Ssat[:-1]) * 2 * np.pi * np.diff(T.RG))]) + np.pi * T.RG[0] ** 2 * Ssat[0]
    sat_b = np.maximum(Msat - np.interp(R50, T.RG, Msat), 0) / (np.pi * T.RG ** 2)
    return lm, Re_kpc, a, sat_b

def theta_all(cl, Sdm, base_b, KB, sci):
    """KB [nnode, nRG] BCG mean Sigma(<R) (with mass). returns theta_E [nnode,5] arcsec."""
    k = (base_b[None, None] + KB[:, None]) * sci + (lib.SIG_K * GH)[None, :, None] - 1; pos = k >= 0; any_ = pos.any(-1)
    j = np.where(any_, k.shape[-1] - 1 - np.argmax(pos[..., ::-1], -1), 0); out = np.zeros(any_.shape); lR = np.log(T.RG); n = len(T.RG)
    for v, i in zip(*np.nonzero(any_)):
        jj = j[v, i]; R = T.RG[jj] if jj == n - 1 else np.exp(np.interp(0, [k[v, i, jj + 1], k[v, i, jj]], lR[[jj + 1, jj]])); out[v, i] = R / T.d_ang(cl.z) * 206264.806
    return out

def pre(name, model):
    f = CB / f'{mf.F(name)}__{model}.npz'
    if f.exists(): return name, model
    cl = mf.load_cluster(name); mod = P.MODELS[model]; yk = YKIND[model]; gy = GY[yk]; gs = GS.get(model, [None]); d2, S2 = T._twohalo_unit(round(cl.z, 3)); bias = {M: T._bias(10 ** M, cl.z) for M in GM}
    gas_b = lib._sbar(cl, cl.ds_gas); sci = sigcrit_inv(cl.z, cl.thE[2])[0]; lm, Re_kpc, a, sat_b = setup(name, cl); V = variants(name, Re_kpc, a)
    KB = {v: (10 ** (lm + dex))[:, None] * U for v, (U, dex) in V.items()}; names = list(V); KBall = np.concatenate([KB[v] for v in names]); sizes = [len(KB[v]) for v in names]
    TH = np.zeros((len(GM), len(gy), len(gs), len(KBall), 5), np.float32)
    for i, M in enumerate(GM):
        r200 = (3 * 10 ** M / (4 * np.pi * 200 * P.rho_crit(cl.z))) ** (1 / 3)
        for j, y in enumerate(gy):
            for k, s in enumerate(gs):
                c = 10 ** y if yk == 'c' else r200 / (10 ** y * mod.k(s))
                try: p = P.from_M200_c(mod, M, c, s, cl.z); S = mod.sigma(T.RG, p)
                except Exception: continue
                if not np.all(np.isfinite(S)): continue
                Sm = lib.sl_sig(S) + bias[M] * S2; TH[i, j, k] = theta_all(cl, None, T._mean_in(T.RG, Sm) + gas_b + sat_b, KBall, sci)
    np.savez_compressed(f, TH=TH, names=np.array(names), sizes=np.array(sizes)); return name, model

# ---- fit ----
class HML(mf.Hier):
    """gNFW etc. with a free population log(M/L) offset mu (dex re Chabrier), likelihood interpolated linearly in exp(L) between offset nodes."""
    def __init__(self, model, z, Ls):                      # Ls [9,N,nM,ny,ns]
        super().__init__(model, z, Ls.max(0), False); self.E9 = np.exp(Ls - self.mx[None, :, None, None, None]); self.names.append('mu'); self.lo = np.append(self.lo, OFFS[0]); self.hi = np.append(self.hi, OFFS[-1]); self.k += 1
    def per_cluster(self, th):
        mu = th[self.names.index('mu')]; p = (mu - OFFS[0]) / (OFFS[1] - OFFS[0]); j = int(min(np.floor(p), len(OFFS) - 2)); f = p - j; self.E = (1 - f) * self.E9[j] + f * self.E9[j + 1]
        return super().per_cluster(th)
def load_all(model):
    names = lib.sl_clusters(); D = [lib.load(n, model) for n in names]; z = np.array([float(d['z']) for d in D]); Lwl = np.array([lib.wl_loglike(d, d['g']) for d in D])
    TB = [np.load(CB / f'{mf.F(n)}__{model}.npz') for n in names]; return names, D, z, Lwl, TB
def sl(D, TB, variant, which=None):
    """SL loglike [N,nM,ny,ns] (or [9,...] for ml)."""
    out = []
    for i, (d, t) in enumerate(zip(D, TB)):
        nm = list(t['names']); sz = list(t['sizes']); o = int(sum(sz[:nm.index(variant)])); n = sz[nm.index(variant)]; TH = t['TH'][..., o:o + n, :].astype(float)
        th, e = d['thE'][:2]; s = np.sqrt(e ** 2 + (lib.SIG_MOD * th) ** 2); lk = -0.5 * ((TH - th) / s) ** 2 - np.log(s); w = np.outer(GW, GW)       # [5 nodes, 5 kappa]
        if variant == 'ml': out.append(np.stack([logsumexp(lk[..., 5 * q:5 * q + 5, :], b=w, axis=(-2, -1)) for q in range(9)]))
        else: out.append(logsumexp(lk, b=w, axis=(-2, -1)))
    return np.array(out) if variant != 'ml' else np.stack(out, 1)
def fit_task(model, variant, seed, nw=32, nsteps=3200, burn=1000):
    names, D, z, Lwl, TB = load_all(model); S = sl(D, TB, variant)
    h = HML(model, z, Lwl[None] + S) if variant == 'ml' else mf.Hier(model, z, Lwl + S, False)
    ch, lp, tau = mf.run_emcee(h, 5100 + seed + 13 * mf.MODELS.index(model) + 31 * ALLV.index(variant), nw=nw, nsteps=nsteps, burn=burn); return model, variant, seed, ch.astype(np.float32), tau
def run_fits(specs, npool=2):
    from multiprocessing import Pool
    jobs = [(m, v, s) for m, v in specs for s in (0, 1) if not (FD / f'{m}__{v}.json').exists()]
    with Pool(npool) as p: res = p.starmap(fit_task, jobs)
    for m, v in sorted({(r[0], r[1]) for r in res}): finish(m, v, [r for r in res if r[:2] == (m, v)])
def finish(model, variant, rs):
    names, D, z, Lwl, TB = load_all(model); S = sl(D, TB, variant)
    h = HML(model, z, Lwl[None] + S) if variant == 'ml' else mf.Hier(model, z, Lwl + S, False); chains = [r[3].astype(float) for r in rs]; cv = mf.convergence(chains, h.names, [r[4] for r in rs])
    flat = np.concatenate([c.reshape(-1, c.shape[-1]) for c in chains]); el, pk, _ = mf.loo_pointwise(h, flat)
    row = dict(model=model, variant=variant, rhat_max=float(cv.rhat.max()), elpd=float(el.sum()), kmax=float(pk.max()), params={n: [float(np.percentile(flat[:, i], q)) for q in (16, 50, 84)] for i, n in enumerate(h.names)})
    if 's0' in h.names: s = mf.shape_mean(h.names, flat, model); row['params']['s0'] = [float(np.percentile(s, q)) for q in (16, 50, 84)]; row['P_s0_gt1'] = float((s > 1).mean())
    if 'mu' in h.names:
        mu = flat[:, h.names.index('mu')]; row['corr_s0_mu'] = float(np.corrcoef(mu, mf.shape_mean(h.names, flat, model))[0, 1]) if 's0' in h.names else None; row['corr_a_mu'] = float(np.corrcoef(mu, flat[:, h.names.index('a')])[0, 1])
    np.savez_compressed(FD / f'{model}__{variant}.npz', elpd_i=el, pk=pk, flat=flat[::max(1, len(flat) // 4000)].astype(np.float32), names=np.array(h.names)); json.dump(row, open(FD / f'{model}__{variant}.json', 'w'), indent=1); print(model, variant, row['params'].get('s0'), round(row['rhat_max'], 3), flush=True)

if __name__ == '__main__':
    a = sys.argv[1]
    if a == 'pre':
        from multiprocessing import Pool
        ms = sys.argv[2:] or lib.MODELS; jobs = [(n, m) for m in ms for n in lib.sl_clusters()]
        with Pool(2) as p:
            for r in p.starmap(pre, jobs, chunksize=1): pass
        print('pre done')
    if a == 'fit': run_fits([tuple(x.split(':')) for x in sys.argv[2:]])

# ---- total-density slopes (typical cluster: z=0.25, population-mean gNFW posterior, median BCG, beta-model gas) ----
def slopes(variant, nd=600, z=0.25):
    f = np.load(FD / f'gnfw__{variant}.npz'); fl = f['flat']; nm = list(f['names']); rng = np.random.default_rng(0); fl = fl[rng.choice(len(fl), min(nd, len(fl)), replace=False)]
    ph = pd.read_csv(lib.OUT / 'bcg_phot.csv').set_index('cluster').loc[lib.sl_clusters()]; lm0 = float(np.median(ph.logL_w1) + np.log10(ML_W1)); Re = float(np.median(np.clip(ph.Re_kpc, 4, 60))) / 1000.; a = Re / 1.8153; mod = P.MODELS['gnfw']
    out = {k: [] for k in ('dm_N', 'dmbcg_N', 'tot_N', 'dm_30', 'tot_30', 'dm_100', 'tot_100', 'fbcg30')}
    for t in fl:
        d = dict(zip(nm, t)); M = d['muM']; g = float(mf.shape_mean(nm, t[None], 'gnfw')[0]); c = 10 ** d['a']; mu = d.get('mu', 0.0); Mb = 10 ** (lm0 + mu)
        rho_s, rs, _ = P.from_M200_c(mod, M, c, g, z); r200 = (3 * 10 ** M / (4 * np.pi * 200 * P.rho_crit(z))) ** (1 / 3); r500 = 0.65 * r200
        rdm = lambda r: rho_s * P.gnfw_rho(r / rs, g); rb = lambda r: Mb * a / (2 * np.pi * r * (r + a) ** 3)
        rc = 0.12 * r500; bet = 0.7; Mg500 = 0.11 * 0.7 * 10 ** M; x5 = r500 / rc; I = np.trapezoid((1 + np.linspace(0, x5, 4000) ** 2) ** (-1.5 * bet) * np.linspace(0, x5, 4000) ** 2, np.linspace(0, x5, 4000)); rg0 = Mg500 / (4 * np.pi * rc ** 3 * I)
        rg = lambda r: rg0 * (1 + (r / rc) ** 2) ** (-1.5 * bet)
        rr = np.geomspace(0.003, 0.03, 30) * r200; lr = np.log(rr)
        for key, fn in (('dm', rdm), ('dmbcg', lambda r: rdm(r) + rb(r)), ('tot', lambda r: rdm(r) + rb(r) + rg(r))): out[key + '_N'].append(-np.polyfit(lr, np.log(fn(rr)), 1)[0])
        for r0, tag in ((0.03, '30'), (0.1, '100')):
            for key, fn in (('dm', rdm), ('tot', lambda r: rdm(r) + rb(r) + rg(r))): out[f'{key}_{tag}'].append(-(np.log(fn(r0 * 1.05)) - np.log(fn(r0 / 1.05))) / (2 * np.log(1.05)))
        out['fbcg30'].append(rb(0.03) / (rdm(0.03) + rb(0.03) + rg(0.03)))
    return {k: [float(np.percentile(v, q)) for q in (16, 50, 84)] for k, v in out.items()}
if __name__ == '__main__' and sys.argv[1] == 'slope':
    res = {v: slopes(v) for v in sys.argv[2:] or ['hern', 'ml']}; json.dump(res, open(FD / 'slopes.json', 'w'), indent=1)
    for v, r in res.items(): print(v, {k: round(x[1], 2) for k, x in r.items()})

def report():
    J = lambda m, v: json.load(open(FD / f'{m}__{v}.json')) if (FD / f'{m}__{v}.json').exists() else None
    Z = lambda m, v: np.load(FD / f'{m}__{v}.npz')
    L = ['## A. gNFW, all BCG variants (WL+SL, 20 clusters, 2 chains each)', '| variant | gamma [16,50,84] | P(g>1) | dELPD vs hern +- se | Rhat max |', '|---|---|---|---|---|']
    eb = Z('gnfw', 'hern')['elpd_i']
    for v in ALLV:
        r = J('gnfw', v); 
        if r is None: continue
        e = Z('gnfw', v)['elpd_i']; d = e - eb; g = r['params']['s0']
        L.append(f"| {v} | {g[1]:.2f} [{g[0]:.2f},{g[2]:.2f}] | {r['P_s0_gt1']:.3f} | {d.sum():+.1f} +- {np.sqrt(len(d) * d.var(ddof=1)):.1f} | {r['rhat_max']:.3f} |")
    z = Z('gnfw', 'ml'); fl = z['flat']; nm = list(z['names']); mu = fl[:, nm.index('mu')]; s0 = mf.shape_mean(nm, fl, 'gnfw')
    L += ['', f"ML free: mu = {np.percentile(mu, 50):+.2f} [{np.percentile(mu, 16):+.2f},{np.percentile(mu, 84):+.2f}] dex re Chabrier; P(mu>0)={np.mean(mu > 0):.2f}; P(mu>+0.25 Salpeter)={np.mean(mu > 0.25):.2f}; P(mu<-0.25)={np.mean(mu < -0.25):.2f}; corr(gamma,mu)={np.corrcoef(s0, mu)[0, 1]:+.2f}",
          f"  gamma binned by mu: " + '; '.join(f"mu in [{a:+.1f},{b:+.1f}): gamma={np.median(s0[(mu >= a) & (mu < b)]):.2f} (n={((mu >= a) & (mu < b)).sum()})" for a, b in ((-0.5, -0.25), (-0.25, 0), (0, 0.25), (0.25, 0.5)) if ((mu >= a) & (mu < b)).sum() > 20)]
    for v in ('hern', 'ml', 'jaffe', 'dpie3', 'icl_3_1'):
        L += ['', f'## B. five models, variant {v}: PSIS-LOO', '| model | dELPD vs best +- se | key params (16,50,84) | Rhat | kmax |', '|---|---|---|---|---|']
        pw = {m: (Z(m, v)['elpd_i'], Z(m, v)['pk']) for m in lib.MODELS if J(m, v)}
        if len(pw) < 5: L.append('(incomplete)'); continue
        best, tot, d, se, dec = lib.rule(pw)
        for m in lib.MODELS:
            p = J(m, v)['params']; f3 = lambda x: f'{x[1]:.2f} [{x[0]:.2f},{x[2]:.2f}]'
            kp = {'nfw': lambda: f"log10 c {f3(p['a'])}", 'gnfw': lambda: f"gamma {f3(p['s0'])}", 'einasto': lambda: f"alpha {f3(p['s0'])}", 'beta': lambda: f"beta {f3(p['s0'])}; rc={10 ** p['a'][1]:.3f} Mpc [{10 ** p['a'][0]:.3f},{10 ** p['a'][2]:.3f}]", 'burkert': lambda: f"log10 c {f3(p['a'])}"}[m]()
            L.append(f"| {m}{' (best)' if m == best else ''} | {d[m]:+.1f} +- {se[m]:.1f}{' DECISIVE' if dec[m] else ''} | {kp} | {J(m, v)['rhat_max']:.3f} | {J(m, v)['kmax']:.2f} |")
    if (FD / 'slopes.json').exists():
        S = json.load(open(FD / 'slopes.json')); L += ['', '## C. density slopes (typical cluster z=0.25, population-mean gNFW posterior), median [16,84]', '| variant | DM 0.003-0.03 r200 | DM+BCG | total (DM+BCG+gas) | DM @30 kpc | total @30 | DM @100 | total @100 | BCG frac of rho @30 kpc |', '|---|---|---|---|---|---|---|---|---|']
        for v, r in S.items(): L.append(f'| {v} | ' + ' | '.join(f'{r[k][1]:.2f} [{r[k][0]:.2f},{r[k][2]:.2f}]' for k in ('dm_N', 'dmbcg_N', 'tot_N', 'dm_30', 'tot_30', 'dm_100', 'tot_100', 'fbcg30')) + ' |')
    open(lib.OUT / f'bcg_stress_tables{lib.SLC}.txt', 'w').write('\n'.join(L)); print('\n'.join(L))
if __name__ == '__main__' and sys.argv[1] == 'report': report()
