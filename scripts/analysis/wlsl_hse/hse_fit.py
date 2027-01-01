"""Joint WL + multi-radius SL + X-ray HSE hierarchical fit. python hse_fit.py <variant> [variant...]   (variants in VAR) -> outputs/analysis/wlsl_hse/fit_<variant>.json
HSE term: d_i (ln M_HSE at r_j) ~ N(ln M_true(<r_j) + ln(1-b_i), C_i), ln(1-b_i) ~ N(ln(1-b0), sigb^2) marginalised analytically (Sherman-Morrison),
b0 ~ N(bmean, bsd) shared by the population, sigb ~ half-normal(0.2). X-ray therefore constrains SHAPE, with normalisation absorbed by b."""
import sys, json, warnings; import hse_lib as H; warnings.filterwarnings('ignore')
import numpy as np, mf, lib, multi_fit as MF
from lib import P
GM = mf.GM
class HierH(mf.Hier):
    def __init__(self, m, z, L, hs, bmean=0.2, bsd=0.1):
        super().__init__(m, z, L, False); self.hs = hs; self.bmean, self.bsd = bmean, bsd
        self.names += ['b0', 'sigb']; self.lo = np.append(self.lo, [-0.3, 0.01]); self.hi = np.append(self.hi, [0.7, 0.8]); self.k += 2
        self.on = hs['A2'] > 0; self.shp = (-1,) + (1,) * 3
    def hse_factor(self, d):
        hs = self.hs; mu = np.log(1 - d['b0']); s2 = d['sigb'] ** 2; A1m = hs['A1'] - mu * hs['A2'].reshape(self.shp)
        q = hs['A0'] - 2 * mu * hs['A1'] + mu ** 2 * hs['A2'].reshape(self.shp) - s2 * A1m ** 2 / (1 + s2 * hs['A2']).reshape(self.shp)
        q = np.where(np.isfinite(q), q, 1e30); ok = self.E > 1e-12; qmin = np.where(ok, q, 1e30).reshape(self.N, -1).min(1); qmin = np.where(self.on, np.minimum(qmin, 1e29), 0.0)
        f = np.exp(-0.5 * (q - qmin.reshape(self.shp))); f = np.where(self.on.reshape(self.shp), f, 1.0)
        const = np.where(self.on, -0.5 * qmin - 0.5 * np.log1p(s2 * hs['A2']) + hs['c0'], 0.0); return f, const
    def per_cluster(self, th):
        d = self._d(th); wM = mf.pop_w(GM, d['muM'], d['sM'])
        m = d['a'] + 0.0 * self.x[:, None]
        wy = mf.pop_w(self.gy[None, None], m[..., None], d['sig'])
        f, const = self.hse_factor(d); E = self.E * f
        if self.gs is not None:
            ws = mf.pop_w(self.gs, d['s0'], d['ss']); E = E @ ws
        else: E = E[..., 0]
        v = np.einsum('nmy,nmy->nm', E, wy)
        return np.log(np.maximum(v @ wM, 1e-300)) + self.mx + const
    def lp(self, th):
        if np.any(th < self.lo) or np.any(th > self.hi): return -np.inf
        d = self._d(th); pr = -0.5 * ((d['muM'] - 14.9) / 0.5) ** 2 - 0.5 * (d['sM'] / 0.5) ** 2 - 0.5 * (d['sig'] / 0.3) ** 2 - 0.5 * ((d['b0'] - self.bmean) / self.bsd) ** 2 - 0.5 * (d['sigb'] / 0.2) ** 2
        if self.gs is not None: pr += -0.5 * (d['ss'] / (0.5 * (self.gs[-1] - self.gs[0]))) ** 2
        l = self.per_cluster(th).sum(); return float(l + pr) if np.isfinite(l) else -np.inf

def hse_arrays(Dt, inv, model, o):
    """per-cluster quadratic-form arrays for variant options o. returns dict(A0,A1 [N,nM,ny,ns], A2 [N], c0 [N])."""
    N = Dt.N; shp = None; A0 = A1 = None; A2 = np.zeros(N); c0 = np.zeros(N); rmin = o.get('rmin', 0.0); sel = H.RADII > rmin + 1e-9
    for i, n in enumerate(Dt.names):
        r = inv[inv.cluster == n].iloc[0]
        if not r.has_x or (o.get('relaxed') and not r.relaxed) or (o.get('nomerger') and r.merger) or n in o.get('dropx', ()): continue
        dat = H.build_data(r, o.get('T', 'dec'), sigmod=o.get('sigmod')); lnM = np.load(H.CAC / f'{mf.F(n)}__{model}__hse.npz')['lnM'].astype(float)
        if o.get('nt'): lnM = lnM + np.log(H.nt_factor(H.RADII, dat['r500']))
        if shp is None: shp = lnM.shape[:3]; A0 = np.zeros((N,) + shp); A1 = np.zeros((N,) + shp)
        d, C = dat['d'][sel], dat['C'][np.ix_(sel, sel)]; Ci = np.linalg.inv(C); u = d - lnM[..., sel]; u = np.where(np.isfinite(u), u, 1e3)
        A0[i] = np.einsum('...i,ij,...j->...', u, Ci, u); A1[i] = u @ Ci.sum(1); A2[i] = Ci.sum(); c0[i] = -0.5 * np.linalg.slogdet(C)[1] - 0.5 * sel.sum() * np.log(2 * np.pi)
    return dict(A0=A0, A1=A1, A2=A2, c0=c0)

VAR = {'base': {}, 'relaxed': dict(relaxed=True), 'b10': dict(bmean=0.1), 'b30': dict(bmean=0.3), 'bwide': dict(bsd=0.3), 'Tiso': dict(T='iso'), 'Tvik': dict(T='vik'),
       'drop100': dict(rmin=0.1), 'drop150': dict(rmin=0.15), 'Tiso_d100': dict(T='iso', rmin=0.1), 'Tvik_d100': dict(T='vik', rmin=0.1), 'nt_d100': dict(nt=True, rmin=0.1), 'drop100_all': dict(rmin=0.1), 'relaxed_drop100': dict(relaxed=True, rmin=0.1), 'nt': dict(nt=True), 'nomerger': dict(nomerger=True), 'sig30': dict(sigmod=0.30), 'sig08': dict(sigmod=0.08), 'xonly': dict(xonly=True, relaxed=False), 'xonly_relaxed': dict(xonly=True, relaxed=True)}
ALLM = lib.MODELS
def job(m, z, L, hs, o, sd, nsteps, burn):
    h = HierH(m, z, L, hs, o.get('bmean', 0.2), o.get('bsd', 0.1)); ch, lp, tau = mf.run_emcee(h, 4100 + sd + 7 * ALLM.index(m), nw=40, nsteps=nsteps, burn=burn); return m, sd, ch.astype(np.float32), tau
def popstats(m, names, flat, z0):
    """population r_-2, r_s [kpc], gamma, local slopes at 50/100 kpc vs NFW with same r_-2"""
    mod = P.MODELS[m]; g = mf.shape_mean(list(names), flat, m) if m in ('gnfw', 'einasto', 'beta') else None; q = lambda x: [float(np.percentile(x, p)) for p in (16, 50, 84)]
    r200 = (3 * 10 ** flat[:, names.index('muM')] / (4 * np.pi * 200 * P.rho_crit(z0))) ** (1 / 3) * 1000; a = flat[:, names.index('a')]; s = g if m in ('gnfw', 'einasto', 'beta') else np.full(len(a), np.nan)
    if mf.YKIND[m] == 'c': rm2 = r200 / 10 ** a; ks = np.array([float(mod.k(x)) if np.isfinite(x) else float(mod.k(None)) for x in s]) if m != 'gnfw' else 2 - s; rs = rm2 / ks
    else: rs = 10 ** a * 1000; ks = np.array([float(mod.k(x)) for x in s]); rm2 = rs * ks
    out = dict(rs=q(rs), rm2=q(rm2), corr_s_lnrs=float(np.corrcoef(s, np.log(rs))[0, 1]) if np.isfinite(s).all() else None, gamma=q(s) if np.isfinite(s).all() else None, P_g_gt1=float((s > 1).mean()) if m == 'gnfw' else None)
    sub = np.random.default_rng(0).choice(len(flat), min(6000, len(flat)), replace=False); sl = lambda R: np.array([-np.gradient(np.log(mod.rho(np.array([R * .99, R * 1.01]) / 1000, (1., rs[j] / 1000) + ((s[j],) if np.isfinite(s[j]) else ()))))[0] / np.log(1.01 / .99) * 1 for j in sub])
    for R in (50, 100):
        sm = sl(R); xn = R / rm2[sub]; sn = 1 + 2 * xn / (1 + xn); out[f'slope{R}'] = q(sm); out[f'dslope{R}'] = q(sm - sn)
    return out
def run(Dt, inv, tag, o, models=ALLM, nsteps=4000, burn=1300):
    from joblib import Parallel, delayed
    N = Dt.N; L = {m: Dt.C(m, 0) for m in models}
    if o.get('xonly'): L = {m: np.where(np.isfinite(L[m]), 0.0, -np.inf) for m in models}
    hs = {m: hse_arrays(Dt, inv, m, o) for m in models}
    res = Parallel(n_jobs=min(20, 2 * len(models)))(delayed(job)(m, Dt.z, L[m], hs[m], o, sd, nsteps, burn) for m in models for sd in range(2)); pw = {}; hy = {}
    for m in models:
        r = [x for x in res if x[0] == m]; h = HierH(m, Dt.z, L[m], hs[m], o.get('bmean', 0.2), o.get('bsd', 0.1)); chains = [x[2].astype(float) for x in r]; cv = mf.convergence(chains, h.names, [x[3] for x in r])
        flat = np.concatenate([c.reshape(-1, c.shape[-1]) for c in chains]); el, pk, _ = mf.loo_pointwise(h, flat); pw[m] = (el, pk); hy[m] = (h.names, flat, cv)
    out = dict(tag=tag, opts=o, n_hse=int((hs[models[0]]['A2'] > 0).sum()), models={}); z0 = float(np.median(Dt.z)); ref = 'gnfw' if 'gnfw' in models else models[0]
    for m in models:
        names, flat, cv = hy[m]; d = pw[m][0] - pw[ref][0]; e = dict(elpd=float(pw[m][0].sum()), d_vs_gnfw=float(d.sum()), se=float(np.sqrt(N * d.var(ddof=1))) if m != ref else 0.0, kmax=float(pw[m][1].max()), rhat=float(cv.rhat.max()))
        q = lambda x: [float(np.percentile(x, p)) for p in (16, 50, 84)]; e['b0'] = q(flat[:, names.index('b0')]); e['sigb'] = q(flat[:, names.index('sigb')]); e.update(popstats(m, names, flat, z0)); out['models'][m] = e
        if m == 'gnfw': np.savez_compressed(H.CAC / f'fit_{tag}.npz', flat=flat[::5].astype(np.float32), el=pw[m][0])
    json.dump(out, open(H.OUTD / f'fit_{tag}.json', 'w'), indent=1)
    print(tag, {m: (round(e['d_vs_gnfw'], 1), round(e['se'], 1), round(e['kmax'], 2), round(e['rhat'], 3), e.get('gamma'), e['rm2'], e['b0']) for m, e in out['models'].items()}, flush=True)
if __name__ == '__main__':
    Dt = MF.Data(); inv = H.inventory()
    for v in sys.argv[1:]:
        full = v in ('base', 'drop100_all'); run(Dt, inv, v, VAR[v], ALLM if full else ['nfw', 'gnfw'])
