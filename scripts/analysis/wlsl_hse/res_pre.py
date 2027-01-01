"""G cubes [nM,ny,ns,nb] (keV): forward-model T(r) increment from HSE for every hierarchical grid cell, ACCEPT bins 50 kpc..1 Mpc. python res_pre.py  (<=8 jobs)"""
import numpy as np, acc_lib as A, mf, lib
from lib import P
from joblib import Parallel, delayed
def cube(name, acc, model, nt):
    f = A.CAC / f'{mf.F(name)}__{model}__res{"nt" if nt else ""}.npz'
    if f.exists(): return
    d = A.load(); p = A.prof(d, acc, 0.05, 1.0); D = A.build(p); mb = A.baryons(name, p, D); z = mf.load_cluster(name).z; r = D['r']
    r500 = float(A.H.inventory().set_index('cluster').r500_Mpc.get(name, 1.0)); wt = A.H.nt_factor(r, r500) if nt else np.ones_like(r)
    mod = P.MODELS[model]; yk = mf.YKIND[model]; gy = mf.GY[yk]; gs = mf.GS.get(model, [None]); M = np.full((len(mf.GM), len(gy), len(gs), len(r)), np.nan)
    for i, lM in enumerate(mf.GM):
        r200 = (3 * 10 ** lM / (4 * np.pi * 200 * P.rho_crit(z))) ** (1 / 3)
        for j, y in enumerate(gy):
            for k, s in enumerate(gs):
                c = 10 ** y if yk == 'c' else r200 / (10 ** y * mod.k(s))
                try: m = mod.mass3d(r, P.from_M200_c(mod, lM, c, s, z))
                except Exception: continue
                if np.all(np.isfinite(m)) and np.all(m > 0): M[i, j, k] = m + mb
    G = np.einsum('ijkb,cb->ijkc', M, D['Mat'] * wt[None]); np.savez_compressed(f, G=G.astype(np.float32), r=r)
if __name__ == '__main__':
    inv = A.H.inventory().set_index('cluster'); jobs = [(n, A.MAP[n], m, nt) for n in inv.index[inv.sl] if n in A.MAP for m in lib.MODELS for nt in (False, True if m in ('nfw', 'gnfw') else False)]
    Parallel(n_jobs=4)(delayed(cube)(*j) for j in jobs); print(len(jobs))
