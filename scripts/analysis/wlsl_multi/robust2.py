"""Follow-up robustness of the multi-radius fit; every variant fits all 5 models + PSIS-LOO.
python robust2.py <variant> ...   variants: base fix200 fix400 floor15 floor20 rho05 rho95 single map_only
Outputs outputs/analysis/wlsl_multi/rob_<variant>.json (+ cache/rob_<variant>.npz with gnfw chain / pointwise ELPD, uncommitted)."""
import sys, json, pathlib, warnings; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'wlsl')); sys.path.insert(0, str(pathlib.Path(__file__).parent)); warnings.filterwarnings('ignore')
import numpy as np, lib, mf
import multi_fit as MF
from lib import P
GM = mf.GM
DROP_MERGER = ['Abell2744', 'MACSJ0717', 'MACS J0416.1-2403', 'Abell 370']          # kappa-peak offsets 120-420 kpc between teams / multiple clumps
VAR = {'base': {}, 'fix200': dict(rs=0.2), 'fix400': dict(rs=0.4), 'floor15': dict(floor=0.15), 'floor20': dict(floor=0.20), 'rho05': dict(rho=0.5), 'rho95': dict(rho=0.95),
       'single': dict(drop=DROP_MERGER), 'map_only': dict(maponly=True)}


class HFix(mf.Hier):      # scale radius fixed (native scale radius of each model), copied from wlsl/audit_fixrs.py
    def __init__(self, m, z_, L, rs):
        super().__init__(m, z_, L, False); mod = P.MODELS[m]
        r200 = (3 * 10 ** GM[None] / (4 * np.pi * 200 * np.array([P.rho_crit(x) for x in z_])[:, None])) ** (1 / 3)
        ns = 1 if self.gs is None else len(self.gs)
        if self.yk == 'c':
            kk = np.broadcast_to(np.asarray(mod.k(self.gs), float), (ns,)) if self.gs is not None else np.ones(1) * float(mod.k(None))
            self.yc = np.log10(r200[:, :, None] / (rs * kk[None, None]))
        else: self.yc = np.full((len(z_), len(GM), ns), np.log10(rs))
        self.sf = 0.05
        for nm, lo, hi in (('a', 0.5, 0.5001), ('sig', self.sf, self.sf + 1e-4)): i = self.names.index(nm); self.lo[i], self.hi[i] = lo, hi
    def per_cluster(self, th):
        d = self._d(th); wM = mf.pop_w(GM, d['muM'], d['sM'])
        wy = mf.pop_w(self.gy[None, None, None], self.yc[..., None], self.sf)
        if self.gs is not None: ws = mf.pop_w(self.gs, d['s0'], d['ss'])
        else: ws = np.ones(1)
        v = np.einsum('nmys,nmsy,s->nm', self.E, wy, ws)
        return np.log(np.maximum(v @ wM, 1e-300)) + self.mx


def mk(m, z, L, rs): return mf.Hier(m, z, L, False) if rs is None else HFix(m, z, L, rs)
def job(m, z, L, rs, sd, nsteps=4000, burn=1300):
    h = mk(m, z, L, rs); ch, lp, tau = mf.run_emcee(h, 900 + sd + 7 * lib.MODELS.index(m) + (0 if rs is None else int(rs * 10)), nw=40, nsteps=nsteps, burn=burn); return m, sd, ch.astype(np.float32), tau


def run(Dt, tag, o):
    from joblib import Parallel, delayed
    MF.FLOOR, MF.RHO = o.get('floor', 0.10), o.get('rho', 0.8); rs = o.get('rs')
    keep = np.array([i for i in range(Dt.N) if Dt.names[i] not in o.get('drop', ()) and (not o.get('maponly') or i in Dt.multi)]); z = Dt.z[keep]
    L = {m: Dt.C(m, 0)[keep] for m in lib.MODELS}
    res = Parallel(n_jobs=2)(delayed(job)(m, z, L[m], rs, sd) for m in lib.MODELS for sd in range(2)); pw = {}; hy = {}
    for m in lib.MODELS:
        r = [x for x in res if x[0] == m]; h = mk(m, z, L[m], rs); chains = [x[2].astype(float) for x in r]; cv = mf.convergence(chains, h.names, [x[3] for x in r])
        flat = np.concatenate([c.reshape(-1, c.shape[-1]) for c in chains]); el, pk, _ = mf.loo_pointwise(h, flat); pw[m] = (el, pk)
        free = [n for n in h.names if not (rs is not None and n in ('a', 'sig'))]; hy[m] = (h.names, flat, float(cv[cv.param.isin(free)].rhat.max()))
    n = len(keep); out = dict(tag=tag, n_clusters=int(n), floor=MF.FLOOR, rho=MF.RHO, rs_fixed_kpc=None if rs is None else int(rs * 1000), models={})
    for m in lib.MODELS:
        d = pw[m][0] - pw['gnfw'][0]; out['models'][m] = dict(elpd=float(pw[m][0].sum()), d_vs_gnfw=float(d.sum()), se=float(np.sqrt(n * d.var(ddof=1))) if m != 'gnfw' else 0.0, kmax=float(pw[m][1].max()), rhat=hy[m][2])
    names, flat, _ = hy['gnfw']; g = mf.shape_mean(names, flat, 'gnfw'); q = lambda x: [float(np.percentile(x, p)) for p in (16, 50, 84)]
    out['gamma'] = q(g); out['P_gt1'] = float((g > 1).mean())
    z0 = float(np.median(z)); r200 = (3 * 10 ** flat[:, names.index('muM')] / (4 * np.pi * 200 * P.rho_crit(z0))) ** (1 / 3) * 1000
    rm2 = r200 / 10 ** flat[:, names.index('a')] if rs is None else np.full(len(g), rs * 1000. * (2 - g))      # r_-2 [kpc]; fixed: r_s = rs
    rs_ = rm2 / (2 - g); out['pop_rs_kpc'] = q(rs_); out['pop_rm2_kpc'] = q(rm2); out['corr_gamma_ln_rs'] = float(np.corrcoef(g, np.log(rs_))[0, 1]) if rs is None else None
    for R in (50, 100):
        x = R / rs_; sl = g + (3 - g) * x / (1 + x); xn = R / rm2; sn = 1 + 2 * xn / (1 + xn)
        out[f'slope{R}'] = q(sl); out[f'slope{R}_nfw_same_rm2'] = q(sn); out[f'dslope{R}'] = q(sl - sn)
    cp = lib.CACHE.parent / 'cache'; np.savez_compressed(MF.CAC / f'rob_{tag}.npz', gam=g[::5].astype(np.float32), el_gnfw=pw['gnfw'][0], keep=keep)
    if rs is not None and (MF.CAC / 'rob_base.npz').exists():
        b = np.load(MF.CAC / 'rob_base.npz'); d = pw['gnfw'][0] - b['el_gnfw']; out['gnfw_d_vs_free'] = [float(d.sum()), float(np.sqrt(n * d.var(ddof=1)))]
        for m in lib.MODELS: pass
    json.dump(out, open(MF.OUTD / f'rob_{tag}.json', 'w'), indent=1); print(tag, json.dumps({k: v for k, v in out.items() if k != 'models'}), {m: (round(v['d_vs_gnfw'], 1), round(v['se'], 1), round(v['kmax'], 2), round(v['rhat'], 3)) for m, v in out['models'].items()}, flush=True)


if __name__ == '__main__':
    Dt = MF.Data()
    for v in sys.argv[1:]: run(Dt, v, VAR[v])
