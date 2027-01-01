"""Diemer+19 c-M-z prior on c_-2 = r200/r_-2 (per cluster, at its z and grid M200; lognormal scatter SIG dex) replacing the free population y-distribution (a, sig pinned).
Applies to all 5 models on their own r_-2 equivalent (beta: r_-2 = r_c k(beta)). Same likelihood cubes / PSIS-LOO as robust2.py.
python cmprior.py free cm16 cm32 -> outputs/analysis/wlsl_multi/cm_<variant>.json (+ cache/cm_<variant>.npz, uncommitted)"""
import sys, json, pathlib, warnings; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'wlsl')); sys.path.insert(0, str(pathlib.Path(__file__).parent)); warnings.filterwarnings('ignore')
import numpy as np, lib, mf
import multi_fit as MF
from lib import P
GM = mf.GM; SIGS = {'cm16': 0.16, 'cm32': 0.32}
_cc = {}
def logc_d19(z):
    """log10 c200c (=r200/r_-2 of NFW) at GM for redshift z, Diemer & Joyce 2019 (colossus, planck18)"""
    key = round(float(z), 4)
    if key not in _cc:
        from colossus.cosmology import cosmology; from colossus.halo import concentration
        cosmo = cosmology.setCosmology('planck18'); _cc[key] = np.log10(np.array([concentration.concentration(10 ** m * cosmo.h, '200c', key, model='diemer19') for m in GM]))
    return _cc[key]
class HCM(mf.Hier):
    def __init__(self, m, z_, L, sf):
        super().__init__(m, z_, L, False); mod = P.MODELS[m]; self.sf = sf; self.z = np.asarray(z_)
        self.lc = np.array([logc_d19(x) for x in z_])                                                    # [N,nM] prior mean of log10 c_-2
        self.r200 = (3 * 10 ** GM[None] / (4 * np.pi * 200 * np.array([P.rho_crit(x) for x in z_])[:, None])) ** (1 / 3)   # Mpc
        ns = 1 if self.gs is None else len(self.gs)
        if self.yk == 'c': self.yc = np.broadcast_to(self.lc[..., None], self.lc.shape + (ns,)).copy()
        else:
            kk = np.array([float(mod.k(b)) for b in self.gs]); self.yc = np.log10(self.r200[..., None] / (10 ** self.lc[..., None] * kk[None, None]))   # log10 r_c [Mpc]
        for nm, lo, hi in (('a', 0.5, 0.5001), ('sig', 0.1, 0.1001)): i = self.names.index(nm); self.lo[i], self.hi[i] = lo, hi
    def wy(self):
        return mf.pop_w(self.gy[None, None, None], self.yc[..., None], self.sf)    # [N,nM,ns,ny]
    def per_cluster(self, th):
        d = self._d(th); wM = mf.pop_w(GM, d['muM'], d['sM'])
        ws = mf.pop_w(self.gs, d['s0'], d['ss']) if self.gs is not None else np.ones(1)
        v = np.einsum('nmys,nmsy,s->nm', self.E, self.wy(), ws); return np.log(np.maximum(v @ wM, 1e-300)) + self.mx
def mk(m, z, L, sf): return mf.Hier(m, z, L, False) if sf is None else HCM(m, z, L, sf)
def job(m, z, L, sf, sd, nsteps=4000, burn=1300):
    h = mk(m, z, L, sf); ch, lp, tau = mf.run_emcee(h, 900 + sd + 7 * lib.MODELS.index(m), nw=40, nsteps=nsteps, burn=burn); return m, sd, ch.astype(np.float32), tau
def logc_stats(h, flat, ref, nd=300, seed=3):
    """per-cluster posterior of log10 c_-2 and of its offset from the D19 mean at the same M (hierarchical posterior given hyper draws; free fit uses its own N(a,sig))
    -> (mean over clusters & draws of log c, mean offset, per-draw cluster-mean offset array, per-draw cluster-mean log c)"""
    rng = np.random.default_rng(seed); th = flat[rng.choice(len(flat), nd, replace=False)]; N = h.N; ns = 1 if h.gs is None else len(h.gs); mod = P.MODELS[h.model]
    gs = h.gs if h.gs is not None else np.array([np.nan]); lcg = np.empty((N, len(GM), len(h.gy), ns))
    for s in range(ns):
        for y_i, y in enumerate(h.gy): lcg[:, :, y_i, s] = y if h.yk == 'c' else np.log10(ref.r200 / (10 ** y * float(mod.k(gs[s]))))
    off = lcg - ref.lc[:, :, None, None]; ol, cl_ = [], []
    for t in th:
        d = h._d(t); wM = mf.pop_w(GM, d['muM'], d['sM'])
        wy = ref.wy() if isinstance(h, HCM) else mf.pop_w(h.gy[None, None, None], d['a'], d['sig'])
        wy = np.broadcast_to(wy, (N, len(GM), ns, len(h.gy))).transpose(0, 1, 3, 2)
        ws = mf.pop_w(gs, d['s0'], d['ss']) if h.gs is not None else np.ones(1)
        W = h.E * wM[None, :, None, None] * wy * ws[None, None, None]; W = W / W.sum((1, 2, 3), keepdims=True)
        ol.append((W * off).sum((1, 2, 3)).mean()); cl_.append((W * lcg).sum((1, 2, 3)).mean())
    return np.array(ol), np.array(cl_)
def run(Dt, tag):
    from joblib import Parallel, delayed
    sf = SIGS.get(tag); z = Dt.z; L = {m: Dt.C(m, 0) for m in lib.MODELS}; MF.FLOOR, MF.RHO = 0.10, 0.8
    res = Parallel(n_jobs=int(__import__('os').environ.get('NJ', 10)))(delayed(job)(m, z, L[m], sf, sd) for m in lib.MODELS for sd in range(2)); out = dict(tag=tag, sig_dex=sf, models={}); pw = {}; extra = {}
    base = np.load(MF.CAC / 'rob_base.npz')['el_gnfw']; n = len(z)
    for m in lib.MODELS:
        r = [x for x in res if x[0] == m]; h = mk(m, z, L[m], sf); chains = [x[2].astype(float) for x in r]; cv = mf.convergence(chains, h.names, [x[3] for x in r])
        flat = np.concatenate([c.reshape(-1, c.shape[-1]) for c in chains]); el, pk, _ = mf.loo_pointwise(h, flat); pw[m] = (el, pk)
        free = [q for q in h.names if not (sf is not None and q in ('a', 'sig'))]; ref = HCM(m, z, L[m], 0.16 if sf is None else sf); ol, cl_ = logc_stats(h, flat, ref)
        q = lambda x: [float(np.percentile(x, p)) for p in (16, 50, 84)]; nm = h.names; o = dict(elpd=float(el.sum()), kmax=float(pk.max()), rhat=float(cv[cv.param.isin(free)].rhat.max()), logc_mean=q(cl_), dlogc_vs_D19=q(ol))
        if sf is None: o['a'] = q(flat[:, nm.index('a')]); o['sig'] = q(flat[:, nm.index('sig')])
        o['muM'] = q(flat[:, nm.index('muM')]); o['d_vs_free_same_model'] = None; out['models'][m] = o; extra[m] = (nm, flat)
        np.save(MF.CAC / f'cm_{tag}_{m}_el.npy', el)
    for m in lib.MODELS:
        d = pw[m][0] - pw['gnfw'][0]; out['models'][m].update(d_vs_gnfw=float(d.sum()), se=float(np.sqrt(n * d.var(ddof=1))) if m != 'gnfw' else 0.0)
        if sf is not None and (MF.CAC / f'cm_free_{m}_el.npy').exists(): f = np.load(MF.CAC / f'cm_free_{m}_el.npy'); dd = pw[m][0] - f; out['models'][m]['d_vs_free_same_model'] = [float(dd.sum()), float(np.sqrt(n * dd.var(ddof=1)))]
    names, flat = extra['gnfw']; g = mf.shape_mean(names, flat, 'gnfw'); q = lambda x: [float(np.percentile(x, p)) for p in (16, 50, 84)]; out['gamma'] = q(g); out['P_gt1'] = float((g > 1).mean())
    z0 = float(np.median(z))
    for m in lib.MODELS:                       # r_-2 and local slopes at the median z, mean sample mass; r_-2 = r200/c with c from the population (free: a; prior: D19(M) at muM)
        names, flat = extra[m]; muM = flat[:, names.index('muM')]; r200 = (3 * 10 ** muM / (4 * np.pi * 200 * P.rho_crit(z0))) ** (1 / 3) * 1000
        if sf is None and m != 'beta': rm2 = r200 / 10 ** flat[:, names.index('a')]
        elif sf is None: rm2 = r200 * 0 + np.nan
        else: rm2 = r200 / 10 ** np.interp(muM, GM, logc_d19(z0))
        if sf is None and m == 'beta': rm2 = 1000 * 10 ** flat[:, names.index('a')] * np.array([float(P.MODELS['beta'].k(b)) for b in mf.shape_mean(names, flat, 'beta')])
        out['models'][m]['r_m2_kpc'] = q(rm2)                                             # population-level r_-2 at median z (prior fits: D19 mean at muM)
        if m == 'gnfw':
            rs_ = rm2 / (2 - g); out['rs_kpc'] = q(rs_)
            for R in (50, 100): x = R / rs_; sl = g + (3 - g) * x / (1 + x); xn = R / rm2; sn = 1 + 2 * xn / (1 + xn); out[f'slope{R}'] = q(sl); out[f'slope{R}_nfw_same_rm2'] = q(sn); out[f'dslope{R}'] = q(sl - sn)
    np.savez_compressed(MF.CAC / f'cm_{tag}.npz', gam=g[::5].astype(np.float32), el_gnfw=pw['gnfw'][0])
    json.dump(out, open(MF.OUTD / f'cm_{tag}.json', 'w'), indent=1); print(tag, json.dumps({k: v for k, v in out.items() if k != 'models'}), flush=True)
if __name__ == '__main__':
    Dt = MF.Data()
    for v in sys.argv[1:]: run(Dt, v)
