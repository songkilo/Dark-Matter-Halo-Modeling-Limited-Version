"""Cored NFW family 'cnfw' for the core-size limit.  rho = rho_s / [(x + b)(1 + x)^2], b = r_core/r_s (b = 0: NFW), i.e. Newman+13 cNFW up to normalisation.
Shape node s = log10(r_core/kpc) - S0 on the 16-node grid of the SIDM fits, so that sidm_xfit.HSX can sample a common r_core (its 'ls' = s). c = r200/r_s of the NFW envelope."""
import numpy as np, sys, pathlib
import acc_lib as A, mf, lib
from lib import P
sys.path.insert(0, str(A.ROOT / 'scripts/analysis/sidm'))
S0 = 1.8; GS_C = np.round(np.arange(-2.0, 1.001, 0.2), 3)            # r_core = 0.63 ... 631 kpc
UB = np.linspace(-4, 1.5, 111); TF = P.TABLE_DIR / 'cnfw.npz'
def mt(x, b):
    b = np.where(abs(b - 1) < 1e-4, 1 + 1e-4, b); A_ = b ** 2 / (1 - b) ** 2; return A_ * np.log1p(x / b) + (1 - A_) * np.log1p(x) + x / (1 + x) / (b - 1)
def rho(x, b): return 1 / ((x + b) * (1 + x) ** 2)
def table():
    if not TF.exists(): np.savez(TF, logT=np.array([np.log(P.project(lambda r, b=10 ** u: rho(r, b), 10 ** P.LOGX)) for u in UB]))
    return P._Table(np.load(TF)['logT'], UB)
class CNFW(P.NFW):
    """p = (rho_s, r_s, s)"""
    name = 'cnfw'; shape_range = (-2.5, 1.5); T = None
    @staticmethod
    def b(p): return 10 ** (p[2] + S0) / 1e3 / p[1]
    @classmethod
    def rho(cls, r, p): return p[0] * rho(np.asarray(r, float) / p[1], cls.b(p))
    @classmethod
    def mass3d(cls, r, p): return 4 * np.pi * p[0] * p[1] ** 3 * mt(np.asarray(r, float) / p[1], cls.b(p))
    @classmethod
    def sigma(cls, R, p):
        if cls.T is None: cls.T = table()
        return p[0] * p[1] * cls.T(np.asarray(R, float) / p[1], np.log10(cls.b(p)))
_f0 = P.from_M200_c
def from_M200_c(model, lM, c, s, z):
    if model is not CNFW: return _f0(model, lM, c, s, z)
    d = 200 * P.rho_crit(z); rs = (3 * 10 ** lM / (4 * np.pi * d)) ** (1 / 3) / c; return d * c ** 3 / (3 * float(mt(c, 10 ** (s + S0) / 1e3 / rs))), rs, s
FINE = 4                                                             # core fits: predictions interpolated to 0.05 dex in r_core
def fine(Dt, k=FINE):
    """replace the predictions of family 'cnfw' in Dt (multi_fit.Data) by finer ones; X-ray arrays: res_fit.arrays(..., dict(fine=k))"""
    import res_fit as R, multi_fit as MF; m = 'cnfw'
    for i, n in enumerate(Dt.names):
        D = dict(Dt.Dm[m][i]); D['PR'] = R.refine(D['PR'], k); Dt.Dm[m][i] = D; Dt.TB[m][i] = R.refine(Dt.TB[m][i], k)
        if n in Dt.TM[m]: Dt.TM[m][n] = R.refine(Dt.TM[m][n], k)
    Dt.Lwl[m] = np.array([MF.wl_scaled(Dt.Dm[m][i], Dt.names[i]) for i in range(Dt.N)]); mf.GS[m] = np.linspace(GS_C[0], GS_C[-1], (len(GS_C) - 1) * k + 1); return Dt
def fit_data(k=FINE):
    """separate Data object with the finer predictions for the fits to mocks (the mocks are drawn from the stored nodes); the T(r) cubes go to the cache of gmock.like"""
    import res_fit as R, multi_fit as MF, gmock; gs = mf.GS['cnfw']; Dt = fine(MF.Data(['cnfw']), k); mf.GS['cnfw'] = gs
    for n in Dt.names:
        if n in A.MAP: gmock._G[n, 'cnfw'] = R.refine(np.load(A.CAC / f'{mf.F(n)}__cnfw__res.npz')['G'].astype(float), k)
    return Dt
P.from_M200_c = from_M200_c; P.MODELS['cnfw'] = CNFW; mf.GS['cnfw'] = GS_C; mf.YKIND['cnfw'] = 'c'
if __name__ == '__main__':                                            # checks
    from scipy.integrate import quad
    z = 0.3
    for s in (-2.0, 0.0, 1.0):
        p = P.from_M200_c(CNFW, 15.0, 5.0, s, z); r200 = (3e15 / (4 * np.pi * 200 * P.rho_crit(z))) ** (1 / 3)
        q = [quad(lambda r: 4 * np.pi * r * r * CNFW.rho(r, p), 0, x)[0] for x in (.05, .3)]; R = np.array([.02, .1, .5])
        S = [2 * quad(lambda l: float(CNFW.rho(np.hypot(x, l), p)), 0, np.inf, limit=300)[0] for x in R]
        print('r_core %.1f kpc' % 10 ** (s + S0), 'M200 err %.1e' % (CNFW.mass3d(r200, p) / 1e15 - 1), 'mass err', np.abs(CNFW.mass3d(np.array([.05, .3]), p) / q - 1).max(), 'sigma err', np.abs(CNFW.sigma(R, p) / S - 1).max())
    pn = _f0(P.NFW, 15.0, 5.0, None, z); pc = P.from_M200_c(CNFW, 15.0, 5.0, -2.0, z); print('smallest core vs NFW at 50 kpc: Sigma %.4f mass %.4f' % (CNFW.sigma(np.array([.05]), pc)[0] / P.NFW.sigma(np.array([.05]), pn)[0], CNFW.mass3d(.05, pc) / P.NFW.mass3d(.05, pn)))
