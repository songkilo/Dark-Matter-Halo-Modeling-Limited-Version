"""X-ray (ACCEPT T(r) forward model) G cubes for the SIDM model: G[nM,nc,ns,nb] = Mat @ (M_NFW + dM_iso + M_bar)(<r_j), same convention as wlsl_hse/res_pre.py (radii 50 kpc-1 Mpc).
dM = M_iso(<r) - M_NFW(<r) is nonzero only for r<r1 (mass matched at r1). python sidm_xray_pre.py [i0 i1] -> outputs/analysis/wlsl_hse/cache/<cluster>__sidm__res.npz"""
import sys, pathlib; HERE = pathlib.Path(__file__).parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[0] / 'wlsl_hse'))
import numpy as np, sidm_pre as SP, sidm_lib as S, mf, lib, acc_lib as A
from lib import P
TAG = 'salp' if A.SALP else 'base'   # SALP=1 env: Salpeter BCG in Jeans (tab_*_salp) + HSE baryons -> cache_salp
def dm_cube(name, r):
    cl = mf.load_cluster(name); bar = SP.baryons(name, cl, TAG); GMg, gyc = mf.GM, mf.GY['c']; nM, nc, ng = len(GMg), len(gyc), len(SP.GG)
    ps = np.array([[P.from_M200_c(P.NFW, M, 10 ** y, None, cl.z) for y in gyc] for M in GMg]); rho_s, r_s = ps[..., 0].ravel(), ps[..., 1].ravel(); B = rho_s.size
    bb = S.Baryons(bar.Mh, bar.ah, None if bar.gas is None else bar.gas); guess = None; dM = np.zeros((B, ng, len(r))); ok = np.zeros((B, ng), bool)
    for k, g in enumerate(SP.GG):
        r1 = r_s * np.exp(g); a0, b0, cv = S.solve_match(rho_s, r_s, r1, bb, guess); guess = np.array([a0, b0]); ok[:, k] = cv
        S._integrate(a0, b0, r1, bb, store=True); Mt = S._integrate.Mtab
        for b in range(B):
            if not cv[b]: continue
            r_in = min(2e-4, 0.02 * r1[b]); lr = np.linspace(np.log(r_in), np.log(r1[b]), Mt.shape[0]); rr = r < r1[b]
            dM[b, k, rr] = np.interp(np.log(r[rr]), lr, Mt[:, b]) - S.nfw_m(r[rr], rho_s[b], r_s[b])
    for b in range(B):                                   # saturate unconverged tail as in sidm_pre.build
        good = np.nonzero(ok[b])[0]
        if len(good) == 0: continue
        for k in range(good[-1] + 1, ng): dM[b, k] = dM[b, good[-1]]
    tab = SP.build(name, TAG); lsm = tab['lsm'].reshape(B, ng); out = np.zeros((nM, nc, len(SP.GS_SIDM), len(r)))
    for b in range(B):
        for si, s in enumerate(SP.GS_SIDM):
            if s <= lsm[b, 0]: w = 10 ** (2 * (s - lsm[b, 0])); out[b // nc, b % nc, si] = dM[b, 0] * w; continue
            t = np.interp(s, lsm[b], np.arange(ng)); i = int(np.floor(t)); f = t - i
            out[b // nc, b % nc, si] = dM[b, i] if i >= ng - 1 else (1 - f) * dM[b, i] + f * dM[b, i + 1]
    return out, cl
def build(name):
    f = A.CAC / f'{mf.F(name)}__sidm__res.npz'
    if f.exists(): return
    d = A.load(); p = A.prof(d, A.MAP[name], 0.05, 1.0); D = A.build(p); mb = A.baryons(name, p, D); r = D['r']; dM, cl = dm_cube(name, r)
    mod = P.NFW; gy = mf.GY['c']; M0 = np.full((len(mf.GM), len(gy), len(r)), np.nan)
    for i, lM in enumerate(mf.GM):
        r200 = (3 * 10 ** lM / (4 * np.pi * 200 * P.rho_crit(cl.z))) ** (1 / 3)
        for j, y in enumerate(gy):
            try: m = mod.mass3d(r, P.from_M200_c(mod, lM, 10 ** y, None, cl.z))
            except Exception: continue
            if np.all(np.isfinite(m)) and np.all(m > 0): M0[i, j] = m + mb
    M = M0[:, :, None, :] + dM; G = np.einsum('ijkb,cb->ijkc', M, D['Mat']); np.savez_compressed(f, G=G.astype(np.float32), r=r); print(name, flush=True)
if __name__ == '__main__':
    names = [n for n in lib.sl_clusters() if n in A.MAP]; i0, i1 = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, len(names))
    for n in names[i0:i1]: build(n)
