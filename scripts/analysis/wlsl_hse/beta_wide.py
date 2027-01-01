"""Cored beta family with the shape grid extended from beta >= 0.7 to beta >= 0.4 (the outer slope 3 beta is then as shallow as 1.2). For beta <= 2/3 the profile never reaches the slope -2, so r_-2
does not exist and the baseline grid stops at 0.7; here the core radius is the scale (k = 1 cancels between c and r_c). python beta_wide.py grids <n_jobs> | fit  -> par_iso_betaw.json"""
import sys, json, time, numpy as np, acc_lib as A, lib, mf, bcg2, multi_pre as MP, multi_fit as MF, res_pre, res_fit as R
from lib import P
class BetaW(P.Beta):
    name = 'betaw'; shape_range = (0.35, 2.0)
    @staticmethod
    def k(b): return P.Beta.k(b) if b > 2 / 3 else 1.0
P.MODELS['betaw'] = BetaW; mf.GS['betaw'] = np.round(np.arange(0.4, 1.501, 0.1), 3); mf.YKIND['betaw'] = 'rc'
def grids(n):
    import beta_wide; t = time.time(); m = 'betaw'; K = {v['name']: v for v in json.load(open(lib.ROOT / 'outputs/analysis/wlsl_multi/kdata.json')).values()}
    if not (lib.CACHE / f'{mf.F(n)}__{m}.npz').exists(): lib.precompute(n, m)
    if not (lib.CACHE / f'{mf.F(n)}__{m}__b{lib.SLC}.npz').exists(): bcg2.pre(n, m)
    if n in K: MP.pre(n, m, np.array(K[n]['R_kpc']) / 1000.)
    if n in A.MAP: res_pre.cube(n, A.MAP[n], m, False)
    return f'{n} {time.time() - t:.0f}s'
if __name__ == '__main__':
    if sys.argv[1] == 'grids':
        from joblib import Parallel, delayed; import beta_wide
        for r in Parallel(n_jobs=int(sys.argv[2]), return_as='generator')(delayed(beta_wide.grids)(n) for n in lib.sl_clusters()): print(r, flush=True)
        sys.exit()
    inv = A.H.inventory().set_index('cluster'); m = 'betaw'; Dt = MF.Data([m, 'beta']); L = Dt.C(m, 0); hs = R.arrays(Dt, inv, m, {}); L0 = Dt.C('beta', 0); h0 = R.arrays(Dt, inv, 'beta', {}); d = [int(np.argmin(abs(mf.GS[m] - b))) for b in mf.GS['beta']]
    a, b = L[..., d], L0; ok = np.isfinite(b) & (b > -200); print('nodes shared with the baseline grid: max |d ln L| lensing %.1e, T(r) %.1e' % (np.abs(a - b)[ok].max(), np.nanmax(np.abs(hs['Q'][0][..., d] - h0['Q'][0]) / (1 + np.abs(h0['Q'][0])))), flush=True)
    h = R.HierR(m, Dt.z, L, hs); X = [mf.run_emcee(h, 8800 + s, nw=40, nsteps=4000, burn=1300) for s in (0, 1)]; ch = [x[0].astype(float) for x in X]; cv = mf.convergence(ch, h.names, [x[2] for x in X]); fl = np.concatenate([x.reshape(-1, h.k) for x in ch]); el, pk, _ = mf.loo_pointwise(h, fl)
    g = np.array(json.load(open(A.OUTD / 'par_iso_gnfw.json'))['elpd_i']); x = el - g; sm = mf.shape_mean(h.names, fl, m); q = lambda v: [float(np.percentile(v, p)) for p in (16, 50, 84)]
    o = dict(elpd_i=[float(v) for v in el], k_i=[float(v) for v in pk], rhat=float(cv.rhat.max()), beta=q(sm), rc_kpc=q(1000 * 10 ** fl[:, h.names.index('a')]), pars={n: q(fl[:, i]) for i, n in enumerate(h.names)}, d_vs_gnfw=[float(x.sum()), float(len(x) ** .5 * x.std(ddof=1))]); json.dump(o, open(A.OUTD / 'par_iso_betaw.json', 'w'), indent=1); print({k: v for k, v in o.items() if k not in ('elpd_i', 'k_i')}, 'kmax', max(pk))
