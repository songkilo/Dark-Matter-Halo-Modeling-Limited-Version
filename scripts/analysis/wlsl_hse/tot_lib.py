"""Total-mass variant of the forward model: every baryon term is removed (gas and member stars in WL and their error terms, gas + satellites + BCG in SL, gas + BCG mass in HSE),
so that the fitted profile describes the TOTAL mass.  use() switches the libraries of this process to it (separate caches); the baseline files are never touched."""
import numpy as np, acc_lib as A, mf, lib, bcg2, multi_pre as MP, multi_fit as MF
from lib import T
D = A.ROOT / 'outputs/analysis/wlsl_hse/cache_total'
FINE = ('Abell 1201',)      # theta_E = 1.5 arcsec: without a BCG the allowed region is narrower than one grid cell, so its likelihood is integrated inside the cells
def fine_table(name, m, nsub=9):
    """[nM,ny,ns] ln of the theta_E likelihood averaged over each (M, y) cell (nsub x nsub points) and over the LOS kappa_ext (integral over theta instead of 5 nodes):
    int N(kappa_ext; 0, SIG_K) L(theta_E) dkappa_ext with kappa_ext = 1 - kbar(theta) at the outermost crossing; same terms as bcg2.pre + multi_fit.Data.sl"""
    from lib import P, GM, GY, GS, YKIND; from shear_cat import sigcrit_inv
    f = D / 'multi' / f'{mf.F(name)}__{m}__fine.npz'
    if f.exists(): return np.load(f)['L']
    cl = mf.load_cluster(name); assert cl.thE is not None; mod = P.MODELS[m]; yk = YKIND[m]; gy = GY[yk]; gs = GS.get(m, [None]); S2 = T._twohalo_unit(round(cl.z, 3))[1]; sci = sigcrit_inv(cl.z, cl.thE[2])[0]
    d = lib.load(name, m)['thE'][:2]; th0, s = d[0], np.sqrt(d[1] ** 2 + (lib.SIG_MOD * d[0]) ** 2); u = (np.arange(nsub) + 0.5) / nsub - 0.5; R1 = T.d_ang(cl.z) / 206264.806
    tg = np.linspace(max(th0 - 6 * s, 1e-3), th0 + 6 * s, 241); lRG = np.log(T.RG); G = lambda x, sd: np.exp(-0.5 * (x / sd) ** 2) / (sd * np.sqrt(2 * np.pi)); L = np.full((len(GM), len(gy), len(gs)), -np.inf)
    for i, M0 in enumerate(GM):
        for j, y0 in enumerate(gy):
            for k, sh in enumerate(gs):
                a = []
                for M in M0 + u * (GM[1] - GM[0]):
                    r200 = (3 * 10 ** M / (4 * np.pi * 200 * P.rho_crit(cl.z))) ** (1 / 3); b = T._bias(10 ** M, cl.z)
                    for y in y0 + u * (gy[1] - gy[0]):
                        p = P.from_M200_c(mod, M, 10 ** y if yk == 'c' else r200 / (10 ** y * mod.k(sh)), sh, cl.z); S = mod.sigma(T.RG, p); kb = T._mean_in(T.RG, S + b * S2) * sci
                        kt = np.interp(np.log(tg * R1), lRG, kb); a.append(np.trapezoid(G(1 - kt, lib.SIG_K) * G(tg - th0, s) * np.maximum(-np.gradient(kt, tg), 0), tg))
                v = np.mean(a); L[i, j, k] = np.log(v) + 0.5 * np.log(2 * np.pi) if v > 0 else -np.inf      # same constant as multi_fit.Data.sl (no 1/sqrt(2 pi))
    np.savez_compressed(f, L=L); return L
def use():
    for s in ('wl', 'multi', 'x'): (D / s).mkdir(parents=True, exist_ok=True)
    lc0 = mf.load_cluster
    def lc(name):
        cl = T.zero_baryons(lc0(name)); cl.eg, cl.es = np.zeros_like(cl.eg), np.zeros_like(cl.es); cl.C = cl.cov.copy(); cl.Cinv = np.linalg.inv(cl.C); cl.logdet = np.linalg.slogdet(cl.C)[1]; return cl
    mf.load_cluster = lc; bcg2.setup = lambda name, cl: (0.0, 1.0, np.zeros_like(T.RG), lambda Mb: np.zeros_like(T.RG))
    A.baryons = lambda name, p, d: np.zeros(len(d['r'])); lib.CACHE = D / 'wl'; MP.CAC = MF.CAC = D / 'multi'; A.CAC = D / 'x'
    sl0 = MF.Data.sl
    def sl(self, m, i, im, **kw): return fine_table(self.names[i], m) if self.names[i] in FINE and m in lib.MODELS else sl0(self, m, i, im, **kw)
    MF.Data.sl = sl
if __name__ == '__main__':      # python tot_lib.py <model>: build the table
    import sys; use(); [fine_table(n, sys.argv[1]) for n in FINE]
