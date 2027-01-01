"""Model grids of mean kappa(<R_j) (z_s=2) at the cached radii, for each multi-SL cluster x model: TH[GM,gy,gs,2(IMF),25(bcg x kappa_ext node),NR].
Same ingredients as bcg2.pre (DM + miscentre + 2-halo + gas + excised satellites + Hernquist BCG, M* node x LOS-kappa node). python multi_pre.py [i0 i1] (cluster index slice)"""
import sys, json, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'wlsl')); sys.path.insert(0, str(pathlib.Path(__file__).parent))
import numpy as np, lib, mf, bcg2
from lib import T, P, GM, GY, GS, YKIND, FMIS, SIGOFF
from shear_cat import sigcrit_inv
OUTD = lib.ROOT / 'outputs/analysis/wlsl_multi'; CAC = OUTD / ('cache' + mf.MSUF + lib.SLC); CAC.mkdir(exist_ok=True)
def kn(Sdm, gas_b, sat_b, Hn, lm, sci, Rk):
    """Sdm mean DM Sigma(<R) on RG. returns [2,25,NR] mean kappa."""
    out = np.zeros((2, 25, len(Rk))); lR = np.log(T.RG); ip = lambda a: np.interp(np.log(Rk), lR, a)
    for im, off in enumerate((0.0, bcg2.DSAL)):
        kb = np.array([ip(Hn(10 ** (lm + off + bcg2.SIG_M * x))) for x in bcg2.GH]); base = ip(Sdm + gas_b + sat_b)
        for ib in range(5):
            for ik in range(5): out[im, ib * 5 + ik] = (base + kb[ib]) * sci + lib.SIG_K * bcg2.GH[ik]
    return out
def pre(name, model, Rk):
    f = CAC / f'{mf.F(name)}__{model}__m.npz'
    if f.exists(): return
    cl = mf.load_cluster(name); mod = P.MODELS[model]; yk = YKIND[model]; gy = mf.GY[yk]; gs = GS.get(model, [None]); d2, S2 = T._twohalo_unit(round(cl.z, 3)); bias = {M: T._bias(10 ** M, cl.z) for M in GM}
    gas_b = lib._sbar(cl, cl.ds_gas); sci = sigcrit_inv(cl.z, cl.thE[2])[0]; lm, a, sat_b, Hn = bcg2.setup(name, cl)
    TH = np.zeros((len(GM), len(gy), len(gs), 2, 25, len(Rk)), np.float32)
    for i, M in enumerate(GM):
        r200 = (3 * 10 ** M / (4 * np.pi * 200 * P.rho_crit(cl.z))) ** (1 / 3)
        for j, y in enumerate(gy):
            for k, s in enumerate(gs):
                c = 10 ** y if yk == 'c' else r200 / (10 ** y * mod.k(s))
                try: p = P.from_M200_c(mod, M, c, s, cl.z); S = mod.sigma(T.RG, p)
                except Exception: continue
                if not np.all(np.isfinite(S)): continue
                Sm = lib.sl_sig(S) + bias[M] * S2; TH[i, j, k] = kn(T._mean_in(T.RG, Sm), gas_b, sat_b, Hn, lm, sci, Rk)
    np.savez_compressed(f, TH=TH, Rk=Rk); print(name, model, flush=True)
if __name__ == '__main__':
    K = json.load(open(OUTD / 'kdata.json')); items = list(K.items()); i0, i1 = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, len(items))
    for k, v in items[i0:i1]:
        for m in lib.MODELS: pre(v['name'], m, np.array(v['R_kpc']) / 1000.)
