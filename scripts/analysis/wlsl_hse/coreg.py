"""Does the core-size limit depend on the NFW envelope of the fitted family?  Truth: rho = rho_s / [(x + b)^G (1 + x)^(3-G)], G = 1.35, b = r_core/r_s (family 'cnfwg'), or a coreless gNFW with gamma = 1.35.
The mocks are fitted with the family of core_fit.py (cored NFW), i.e. the envelope is wrong by construction.
python coreg.py check | grids <n_jobs> | mock <r_core kpc, 0 = gNFW> <rep0> <rep1> -> coreg_mock_<r>_<rep0>.csv | sum"""
import sys, glob, json, numpy as np, pandas as pd, acc_lib as A, core_lib as CL, mf, lib
from lib import P
G_ENV = 1.35; GS_G = np.array([-0.6, -0.4, -0.2]); TF = P.TABLE_DIR / 'cnfwg135.npz'; XG, WG = np.polynomial.legendre.leggauss(160)
def rho(x, b): return (x + b) ** -G_ENV * (1 + x) ** (G_ENV - 3)
def mt(x, b):
    """int_0^x t^2 rho(t) dt, Gauss-Legendre in ln t"""
    x = np.asarray(x, float); u = 0.5 * 18 * (XG - 1); t = x[..., None] * np.exp(u); return (t ** 3 * rho(t, np.asarray(b, float)[..., None] if np.ndim(b) else b) * WG).sum(-1) * 9
def table():
    if not TF.exists(): np.savez(TF, logT=np.array([np.log(P.project(lambda r, b=10 ** u: rho(r, b), 10 ** P.LOGX)) for u in CL.UB]))
    return P._Table(np.load(TF)['logT'], CL.UB)
class CNFWG(CL.CNFW):
    name = 'cnfwg'; T = None
    @classmethod
    def rho(cls, r, p): return p[0] * rho(np.asarray(r, float) / p[1], cls.b(p))
    @classmethod
    def mass3d(cls, r, p): return 4 * np.pi * p[0] * p[1] ** 3 * mt(np.asarray(r, float) / p[1], cls.b(p))
    @classmethod
    def sigma(cls, R, p):
        if cls.T is None: cls.T = table()
        return p[0] * p[1] * cls.T(np.asarray(R, float) / p[1], np.log10(cls.b(p)))
_f1 = P.from_M200_c
def from_M200_c(model, lM, c, s, z):
    if model is not CNFWG: return _f1(model, lM, c, s, z)
    d = 200 * P.rho_crit(z); rs = (3 * 10 ** lM / (4 * np.pi * d)) ** (1 / 3) / c; return d * c ** 3 / (3 * float(mt(c, 10 ** (s + CL.S0) / 1e3 / rs))), rs, s
P.from_M200_c = from_M200_c; P.MODELS['cnfwg'] = CNFWG; mf.GS['cnfwg'] = GS_G; mf.YKIND['cnfwg'] = 'c'
def one(n):
    import coreg, res_pre, bcg2, multi_pre as MP          # registers the family in the worker
    K = {v['name']: v for v in json.load(open(lib.ROOT / 'outputs/analysis/wlsl_multi/kdata.json')).values()}; m = 'cnfwg'
    if not (lib.CACHE / f'{mf.F(n)}__{m}.npz').exists(): lib.precompute(n, m)
    if not (lib.CACHE / f'{mf.F(n)}__{m}__b{lib.SLC}.npz').exists(): bcg2.pre(n, m)
    if n in K: MP.pre(n, m, np.array(K[n]['R_kpc']) / 1000.)
    if n in A.MAP: res_pre.cube(n, A.MAP[n], m, False)
    return n
if __name__ == '__main__':
    import coreg as CG; job = sys.argv[1]                  # classes of the imported module are the registered ones
    if job == 'check':
        from scipy.integrate import quad
        z = 0.3; C = CG.CNFWG; r200 = (3e15 / (4 * np.pi * 200 * P.rho_crit(z))) ** (1 / 3)
        for s in GS_G:
            p = P.from_M200_c(C, 15.0, 5.0, s, z); R = np.array([.02, .1, .5]); q = [quad(lambda r: 4 * np.pi * r * r * C.rho(r, p), 0, x, epsrel=1e-9)[0] for x in (.02, .3)]; S = [2 * quad(lambda l: float(C.rho(np.hypot(x, l), p)), 0, np.inf, limit=400)[0] for x in R]
            print('r_core %.1f' % 10 ** (s + CL.S0), 'M200 %.1e' % (C.mass3d(r200, p) / 1e15 - 1), 'mass %.1e' % np.abs(C.mass3d(np.array([.02, .3]), p) / q - 1).max(), 'sigma %.1e' % np.abs(C.sigma(R, p) / S - 1).max())
        x = np.array([.02, .3]); print('b -> 0 against gNFW: mass', mt(x, 1e-7) / P.MODELS['gnfw'].mt(x, G_ENV) - 1, 'gNFW node', mf.GS['gnfw'][np.argmin(abs(mf.GS['gnfw'] - G_ENV))])
    elif job == 'grids':
        from joblib import Parallel, delayed
        for r in Parallel(n_jobs=int(sys.argv[2]), return_as='generator')(delayed(CG.one)(n) for n in lib.sl_clusters()): print(r, flush=True)
    elif job == 'mock':
        import gmock, resume, multi_fit as MF, res_fit as R, sidm_fit as SF, sidm_xfit as SX, core_fit as CF
        rc, r0, r1 = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); mt_ = 'gnfw' if rc == 0 else 'cnfwg'; ks = int(np.argmin(abs(mf.GS['gnfw'] - G_ENV))) if rc == 0 else int(np.argmin(abs(10 ** (GS_G + CL.S0) - rc)))
        inv = A.H.inventory().set_index('cluster'); Dt = MF.Data(['cnfw', mt_]); G = gmock.Gen(Dt, mt_, ks, R.arrays(Dt, inv, mt_, {})); DF = CL.fit_data(); f = A.OUTD / f'coreg_mock_{rc}_{r0}.csv'; rows = resume.rows(f)
        for rep in resume.todo(rows, r0, r1):
            L, hs = gmock.like(DF, 'cnfw', G.draw(np.random.default_rng([79, rc, rep]))); h = SX.HSX(Dt.z, L, hs, None, 'free'); ch, tau = SF.fit(h, 900 + rep, nw=24, nsteps=1500, burn=500); s = CF.summ(CF.flat([ch.astype(float)]), h.names)
            rows.append(dict(truth=rc, rep=rep, tau=float(np.max(tau)), **s)); print(rc, rep, round(s['ul95_linprior'], 1), flush=True); pd.DataFrame(rows).to_csv(f, index=False)
    else:
        u = {k: json.load(open(A.OUTD / f'core_common{k}.json'))['ul95_linprior'] for k in ('', '_salp')}
        for r in (0, 16, 25, 40):
            F = glob.glob(str(A.OUTD / f'coreg_mock_{r}_*.csv'))
            if F: d = pd.concat(map(pd.read_csv, F)).ul95_linprior; print(r, len(d), 'median UL %.1f' % d.median(), 'n <= real', {k or 'base': int((d <= v).sum()) for k, v in u.items()})
