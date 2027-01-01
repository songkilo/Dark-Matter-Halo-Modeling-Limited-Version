"""Per-cluster SIDM tables + registration of a 'sidm' model in the existing WL+SL pipeline (lib.precompute / bcg2.pre / multi_pre.pre).
Shape parameter s = log10 sigma/m_eff, sigma/m_eff = (sigma/m)(t_age/5Gyr) [cm2/g]. python sidm_pre.py <tag> [i0 i1]   tag: base (Chabrier baryons) | nobar | salp
Tables: outputs/analysis/sidm/cache/tab_<cluster>_<tag>.npz  (scratch)"""
import sys, os, json, pathlib, warnings; HERE = pathlib.Path(__file__).parent; sys.path.insert(0, str(HERE))
for p in (HERE.parents[0] / 'wlsl', HERE.parents[0] / 'wlsl_multi'): sys.path.insert(0, str(p))
warnings.filterwarnings('ignore')
import numpy as np, lib, mf, bcg2, sidm_lib as S
from lib import T, P
ROOT = lib.ROOT; OUTD = ROOT / 'outputs/analysis/sidm'; CAC = OUTD / 'cache'; CAC.mkdir(parents=True, exist_ok=True)
GS_SIDM = np.round(np.arange(-2.0, 1.001, 0.2), 3)
GG = np.log(np.geomspace(0.002, 3.0, 28))            # ln(r1/r_s)
class SIDM(P.NFW):
    name = 'sidm'; shape_range = (-2.5, 1.5)
    TAB = None; KEY = {}
    @classmethod
    def sigma(cls, R, p):
        Sn = P.NFW.sigma(R, p[:2]); iM, ic = cls.KEY[(p[0], p[1])]; s = p[2]
        return Sn + cls.delta(iM, ic, s)
    @classmethod
    def delta(cls, iM, ic, s):
        sm = cls.TAB['lsm'][iM, ic]; D = cls.TAB['dS'][iM, ic].astype(float); t = np.interp(s, sm, np.arange(len(sm)))   # sm monotone
        if s <= sm[0]: return D[0] * 10 ** (2 * (s - sm[0]))
        i = int(np.floor(t)); f = t - i
        return D[i] if i >= len(sm) - 1 else (1 - f) * D[i] + f * D[i + 1]
P.MODELS['sidm'] = SIDM; mf.GS['sidm'] = GS_SIDM; mf.YKIND['sidm'] = 'c'
def baryons(name, cl, tag):
    lm, a, _, _ = bcg2.setup(name, cl)
    if tag == 'salp': lm = lm + bcg2.DSAL
    if tag == 'nobar': return S.NOBARY
    return S.Baryons(10 ** lm, a, cl.gas_m3)
def build(name, tag='base', force=False):
    f = CAC / f'tab_{mf.F(name)}_{tag}.npz'
    if f.exists() and not force: return dict(np.load(f))
    cl = mf.load_cluster(name); bar = baryons(name, cl, tag); GMg, gyc = mf.GM, mf.GY['c']; nM, nc, ng = len(GMg), len(gyc), len(GG)
    ps = np.array([[P.from_M200_c(P.NFW, M, 10 ** y, None, cl.z) for y in gyc] for M in GMg]); rho_s, r_s = ps[..., 0].ravel(), ps[..., 1].ravel(); B = rho_s.size
    bb = S.Baryons(bar.Mh, bar.ah, None if bar.gas is None else bar.gas)           # scalars broadcast
    guess = None; lsm = np.zeros((B, ng)); ok = np.zeros((B, ng), bool); sol = []
    for k, g in enumerate(GG):
        r1 = r_s * np.exp(g); a0, b0, cv = S.solve_match(rho_s, r_s, r1, bb, guess); guess = np.array([a0, b0]); sol.append((a0, b0, cv)); ok[:, k] = cv
        lsm[:, k] = np.log10(S.sigma_m_eff(rho_s, r_s, r1, b0))
    dS = np.zeros((B, ng, len(T.RG)), np.float32)
    for k in range(ng):
        r1 = r_s * np.exp(GG[k]); tab = S._integrate(sol[k][0], sol[k][1], r1, bb, store=True)[2]
        for b in range(B):
            if ok[b, k]: dS[b, k] = S.delta_sigma(T.RG, rho_s[b], r_s[b], r1[b], tab[:, b])
    lsm = np.maximum.accumulate(np.where(ok, lsm, -np.inf), axis=1)
    for b in range(B):                                                              # unconverged tail: saturate at last converged node
        good = np.nonzero(ok[b])[0]
        if len(good) == 0: dS[b] = 0; lsm[b] = np.linspace(-9, -8, ng); continue
        j = good[-1]
        for k in range(j + 1, ng): dS[b, k] = dS[b, j]; lsm[b, k] = lsm[b, j] + 1e-3 * (k - j)
        bad = [k for k in range(j) if not ok[b, k]]
        for k in bad: lsm[b, k] = lsm[b, k - 1] + 1e-3 if k > 0 else -9
    out = dict(lsm=lsm.reshape(nM, nc, ng), dS=dS.reshape(nM, nc, ng, -1), ok=ok.reshape(nM, nc, ng)); np.savez_compressed(f, **out); return out
def register(name, tag='base'):
    cl = mf.load_cluster(name); SIDM.TAB = build(name, tag); SIDM.KEY = {}
    for i, M in enumerate(mf.GM):
        for j, y in enumerate(mf.GY['c']): p = P.from_M200_c(P.NFW, M, 10 ** y, None, cl.z); SIDM.KEY[(p[0], p[1])] = (i, j)
def pre_all(name, tag='base'):
    import multi_pre as MP, json as js
    register(name, tag); K = js.load(open(ROOT / 'outputs/analysis/wlsl_multi/kdata.json')); rec = [v for v in K.values() if v['name'] == name]
    nm = 'sidm' + ('' if tag == 'base' else '_' + tag)
    if nm != 'sidm': P.MODELS[nm] = SIDM; mf.GS[nm] = GS_SIDM; mf.YKIND[nm] = 'c'
    for fn in (lambda: lib.precompute(name, nm), lambda: bcg2.pre(name, nm)):
        pass
    lib.precompute(name, nm); bcg2.pre(name, nm)
    if rec: MP.pre(name, nm, np.array(rec[0]['R_kpc']) / 1000.)
if __name__ == '__main__':
    tag = sys.argv[1]; names = lib.sl_clusters(); i0, i1 = (int(sys.argv[2]), int(sys.argv[3])) if len(sys.argv) > 3 else (0, len(names))
    import time
    for n in names[i0:i1]:
        t = time.time(); pre_all(n, tag); print(n, tag, f'{time.time()-t:.0f}s', flush=True)
