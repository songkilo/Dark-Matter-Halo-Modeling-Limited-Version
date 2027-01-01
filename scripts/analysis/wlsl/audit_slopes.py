"""Audit C: like-for-like slopes. python audit_slopes.py fit | slopes
fit: re-fits the base WL+SL gNFW hierarchy (bcg2 measured Hernquist BCG, Chabrier; same likelihood as gamma_robust 'base') and variants with the
     scale radius r_s FIXED (Sand-style, 400/200 kpc) -> chains in outputs/analysis/wlsl/audit_chain_<tag>.npz
slopes: local DM log-slope, total (DM+BCG+gas) slope averaged over 0.003-0.03 r200 and at 30 kpc, per-cluster gamma (r_s free / fixed 400, flat priors)."""
import sys, warnings, json; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent)); warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lib, bcg2, mf
from lib import T, P
from scipy.special import logsumexp, gamma as Gam
from shear_cat import sigcrit_inv
OUT = lib.OUT; GM, GY, GS = mf.GM, mf.GY['c'], mf.GS['gnfw']
names = lib.sl_clusters(); N = len(names); m = 'gnfw'
Dm = [lib.load(n, m) for n in names]; z = np.array([float(d['z']) for d in Dm])
Lwl = np.array([lib.wl_loglike(d, d['g']) for d in Dm])
TB = [np.load(lib.CACHE / f'{mf.F(n)}__{m}__b{lib.SLC}.npz')['TH'].astype(float) for n in names]
def SLL(im=0, smod=0.10):
    o = []
    for i in range(N):
        th, e = Dm[i]['thE'][:2]; s = np.sqrt(e ** 2 + (smod * th) ** 2)
        o.append(logsumexp(-0.5 * ((TB[i][..., im, :] - th) / s) ** 2 - np.log(s), b=np.outer(bcg2.GW, bcg2.GW).ravel(), axis=-1))
    return np.array(o)
L_sl = Lwl + SLL()
rhoc = np.array([P.rho_crit(zz) for zz in z])
R200 = (3 * 10 ** GM[None] / (4 * np.pi * 200 * rhoc[:, None])) ** (1 / 3)        # [N,nM] Mpc

class HFixRs(mf.Hier):
    """r_s (NOT r_-2) fixed to rs_fix Mpc for every halo: log10 c_-2 = log10(r200 / (rs_fix (2-gamma)))."""
    def __init__(self, z_, L, rs_fix):
        super().__init__(m, z_, L, False); self.R200 = (3 * 10 ** GM[None] / (4 * np.pi * 200 * np.array([P.rho_crit(x) for x in z_])[:, None])) ** (1 / 3); self.rsf = rs_fix
        self.yc = np.log10(self.R200[:, :, None] / (rs_fix * (2 - self.gs)[None, None]))      # [N,nM,ns]
        self.sf = 0.05
        for nm, lo, hi in (('a', 0.5, 0.5001), ('sig', self.sf, self.sf + 1e-4)): i = self.names.index(nm); self.lo[i], self.hi[i] = lo, hi
    def per_cluster(self, th):
        d = self._d(th); wM = mf.pop_w(GM, d['muM'], d['sM'])
        ws = mf.pop_w(self.gs, d['s0'], d['ss'])
        wy = np.exp(-0.5 * ((self.gy[None, None, None] - self.yc[..., None]) / self.sf) ** 2); wy = wy / wy.sum(-1, keepdims=True)    # [N,nM,ns,ny] (normalised on grid)
        v = np.einsum('nmys,nmsy,s->nm', self.E, wy, ws)
        return np.log(np.maximum(v @ wM, 1e-300)) + self.mx

def run(tag, seed):
    f = OUT / f'audit_chain_{tag}.npz'
    if f.exists(): return tag
    if tag == 'base': h = mf.Hier(m, z, L_sl, False)
    elif tag == 'wl': h = mf.Hier(m, z, Lwl, False)
    else: h = HFixRs(z, L_sl if not tag.endswith('_wl') else Lwl, float(tag.split('rs')[1].split('_')[0]) / 1000)
    ch, lp, tau = mf.run_emcee(h, seed, nw=40, nsteps=3500, burn=1000)
    flat = ch.reshape(-1, ch.shape[-1])[::5]; np.savez_compressed(f, flat=flat.astype(np.float32), names=np.array(h.names), lp=lp.reshape(-1)[::5])
    # split R-hat on s0
    sh = ch[:, :, h.names.index('s0')].T; rh = mf.split_rhat_ess(sh[:, ::10])[0]; print(tag, 'gamma', np.percentile(flat[:, h.names.index('s0')], [16, 50, 84]).round(2), 'rhat', round(rh, 3), flush=True)
    return tag

if sys.argv[1] == 'fit':
    from joblib import Parallel, delayed
    tags = sys.argv[2:] or ['base', 'rs400', 'rs200', 'wl', 'rs400_wl']
    Parallel(n_jobs=2)(delayed(run)(t, 11 + i) for i, t in enumerate(tags))

# ---------------------------------------------------------------- slopes
def gnfw_slope(r, rs, g): x = r / rs; return g + (3 - g) * x / (1 + x)
def rho_gnfw(r, M, c2, g, zz):
    p = P.from_M200_c(P.GNFW, M, c2, g, zz); return P.GNFW.rho(r, p), p
def rho_hern(r, Mb, a): return Mb * a / (2 * np.pi * r * (r + a) ** 3)
def gas_rho(cl, r):
    if cl.gas_m3 is not None: r3, m3 = cl.gas_m3; return np.interp(r, r3, np.gradient(m3, r3) / (4 * np.pi * r3 ** 2))
    n = min(3, len(cl.ds_gas)); ok = cl.ds_gas[:n] > 0
    if ok.sum() < 2: return np.zeros_like(r)
    sl = np.polyfit(np.log(cl.R[:n][ok]), np.log(cl.ds_gas[:n][ok]), 1)[0]; s_ = float(np.clip(-sl, 0.3, 1.8))
    Sbar0 = 2 * cl.ds_gas[:n][ok][0] / s_; R0 = cl.R[:n][ok][0]            # mean Sigma(<R) = Sbar0 (R/R0)^-s
    Sig0 = Sbar0 * (2 - s_) / 2 * (1.0 / R0) ** -s_ * R0 ** s_ if False else Sbar0 * (2 - s_) / 2 * R0 ** s_    # Sigma(R)=Sig0 R^-s
    rho0 = Sig0 * Gam((s_ + 1) / 2) / (np.sqrt(np.pi) * Gam(s_ / 2)); return rho0 * r ** -(s_ + 1)
RR = np.array([10, 30, 50, 100, 200]) / 1000.

def stats(x): x = np.asarray(x); return [float(np.percentile(x, q)) for q in (16, 50, 84)]
def fmt(s): return f'{s[1]:.2f} [{s[0]:.2f},{s[2]:.2f}]'

if sys.argv[1] == 'slopes':
    rng = np.random.default_rng(1); res = {}
    c = np.load(OUT / 'audit_chain_base.npz'); flat, nm = c['flat'].astype(float), list(c['names']); h = mf.Hier(m, z, L_sl, False)
    idx = rng.choice(len(flat), 400, replace=False); th = flat[idx]
    ph = pd.read_csv(OUT / 'bcg_phot.csv').set_index('cluster')
    # ---- population-typical halo (hyper draws): M200=10^muM, c_-2=10^a, gamma=s0 -> local DM slopes and total slopes (typical BCG: logM*=12.3 Chab, a_H from R_e=25 kpc)
    z0 = 0.22; aH0 = 0.025 / 1.8153; Mb0 = 10 ** (12.3)
    pop = {k: [] for k in ('dm10', 'dm30', 'dm50', 'dm100', 'dm200', 'tot_avg', 'tot30', 'tot_avg_salp', 'dm_avg', 'rs_kpc', 'rm2_kpc', 'cNFWtot_avg')}
    for t in th:
        d = dict(zip(nm, t)); M, c2, g = d['muM'], 10 ** d['a'], d['s0']; rho, p = rho_gnfw(RR, M, c2, g, z0); rs = p[1]
        for k, r in zip(('dm10', 'dm30', 'dm50', 'dm100', 'dm200'), RR): pop[k].append(gnfw_slope(r, rs, g))
        pop['rs_kpc'].append(rs * 1000); pop['rm2_kpc'].append(rs * (2 - g) * 1000)
        r200 = (3 * 10 ** M / (4 * np.pi * 200 * P.rho_crit(z0))) ** (1 / 3); rr = np.geomspace(0.003, 0.03, 20) * r200
        rd, _ = rho_gnfw(rr, M, c2, g, z0)
        for key, off in (('tot_avg', 0.0), ('tot_avg_salp', 0.27)):
            rt = rd + rho_hern(rr, Mb0 * 10 ** off, aH0); pop[key].append(-np.polyfit(np.log(rr), np.log(rt), 1)[0])
        pop['dm_avg'].append(-np.polyfit(np.log(rr), np.log(rd), 1)[0])
        r30 = np.array([0.03]); rt30 = lambda r: rho_gnfw(r, M, c2, g, z0)[0] + rho_hern(r, Mb0, aH0)
        e = 1e-3; pop['tot30'].append(-(np.log(rt30(r30 * (1 + e))) - np.log(rt30(r30 * (1 - e)))) / (np.log(1 + e) - np.log(1 - e)))
        # NFW with same M200, c_-2 for reference total slope
        rn, _ = rho_gnfw(rr, M, c2, 1.0, z0); pop['cNFWtot_avg'].append(-np.polyfit(np.log(rr), np.log(rn + rho_hern(rr, Mb0, aH0)), 1)[0])
    res['pop'] = {k: stats(v) for k, v in pop.items()}
    # NFW reference local slope at same c_-2: 1+2x/(1+x), x=r/r_s with rs=r_-2
    rn_ = np.median(pop['rm2_kpc']) / 1000 if False else None
    # ---- per-cluster: hierarchical posterior sample per hyper draw; DM local slope, total slope, gamma
    tab = []
    for i, n in enumerate(names):
        cl = mf.load_cluster(n); lm, aH, _, _ = bcg2.setup(n, cl); Mb = 10 ** lm
        w = {k: [] for k in ('g', 'dm30', 'dm50', 'dm100', 'tot_avg', 'tot30', 'dm_avg', 'tot_avg_salp')}
        for t in th[:250]:
            d = dict(zip(nm, t)); E = h.E[i]
            wM = np.exp(-0.5 * ((GM - d['muM']) / d['sM']) ** 2) / d['sM']; wy = np.exp(-0.5 * ((GY[None] - d['a']) / d['sig']) ** 2) / d['sig']
            ws = np.exp(-0.5 * ((GS - d['s0']) / d['ss']) ** 2) / d['ss']
            pw = E * wM[:, None, None] * wy[0][None, :, None] * ws[None, None]; pw = pw.ravel() / pw.sum()
            k = rng.choice(len(pw), p=pw); a_, b_, c_ = np.unravel_index(k, E.shape); M, c2, g = GM[a_], 10 ** GY[b_], GS[c_]
            r200 = (3 * 10 ** M / (4 * np.pi * 200 * P.rho_crit(cl.z))) ** (1 / 3); rr = np.geomspace(0.003, 0.03, 20) * r200
            rd, p = rho_gnfw(rr, M, c2, g, cl.z); rs = p[1]; rg = gas_rho(cl, rr)
            w['g'].append(g)
            for kk, r in (('dm30', .03), ('dm50', .05), ('dm100', .1)): w[kk].append(gnfw_slope(r, rs, g))
            w['dm_avg'].append(-np.polyfit(np.log(rr), np.log(rd), 1)[0])
            for kk, off in (('tot_avg', 0.0), ('tot_avg_salp', 0.27)): w[kk].append(-np.polyfit(np.log(rr), np.log(rd + rg + rho_hern(rr, Mb * 10 ** off, aH)), 1)[0])
            f30 = lambda r: rho_gnfw(r, M, c2, g, cl.z)[0] + gas_rho(cl, np.atleast_1d(r)) + rho_hern(r, Mb, aH); e = 1e-3
            w['tot30'].append(-(np.log(f30(.03 * (1 + e))) - np.log(f30(.03 * (1 - e)))) / (np.log(1 + e) - np.log(1 - e)))
        row = dict(cluster=n, r200_kpc=float(r200 * 1000), logMstar=float(lm), Re_kpc=float(aH * 1.8153 * 1000))
        for kk, v in w.items(): row[kk] = fmt(stats(np.array(v).ravel()))
        # flat-prior individual-cluster gamma: r_s free (marginalise M, y uniform) and r_s fixed (400 kpc)
        for lab, LL in (('SL+WL', L_sl[i]), ('WL', Lwl[i])):
            pf = np.exp(LL - LL.max()); gf = pf.sum((0, 1)); gf /= gf.sum(); cdf = np.cumsum(gf); row[f'g_free_{lab}'] = f'{np.interp(.5, cdf, GS):.2f} [{np.interp(.16, cdf, GS):.2f},{np.interp(.84, cdf, GS):.2f}]'
            for rsf in (0.4, 0.2):
                yc = np.log10(R200[i][:, None] / (rsf * (2 - GS)[None])); wyc = np.exp(-0.5 * ((GY[None, None] - yc[..., None]) / 0.05) ** 2); wyc /= wyc.sum(-1, keepdims=True)     # [nM,ns,ny]
                pg = np.einsum('mys,msy->s', np.exp(LL - LL.max()), wyc); pg /= pg.sum(); cdf = np.cumsum(pg); row[f'g_rs{int(rsf * 1000)}_{lab}'] = f'{np.interp(.5, cdf, GS):.2f} [{np.interp(.16, cdf, GS):.2f},{np.interp(.84, cdf, GS):.2f}]'
        tab.append(row); print(n, row['g'], row['dm_avg'], row['tot_avg'], row['tot30'], flush=True)
    df = pd.DataFrame(tab); df.to_csv(OUT / 'audit_percluster.csv', index=False); json.dump(res, open(OUT / 'audit_pop.json', 'w'), indent=1)
    print(json.dumps({k: fmt(v) for k, v in res['pop'].items()}, indent=1))
    # population gamma for each fit
    for tag in ('base', 'rs400', 'rs200', 'wl', 'rs400_wl'):
        f = OUT / f'audit_chain_{tag}.npz'
        if f.exists(): cc = np.load(f); print(tag, 'gamma', fmt(stats(cc['flat'][:, list(cc['names']).index('s0')])), 'P>1', float((cc['flat'][:, list(cc['names']).index('s0')] > 1).mean()))
