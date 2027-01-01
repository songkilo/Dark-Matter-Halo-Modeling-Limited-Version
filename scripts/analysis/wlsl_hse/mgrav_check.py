"""ACCEPT Mgrav(<r) per bin vs total-mass model of the joint (WL+SL+X, NFW grid, f=0.8) per-cluster MAP cell. python mgrav_check.py"""
import numpy as np, pandas as pd, res_fit as R, multi_fit as MF, acc_lib as A, mf
from lib import P
Dt = MF.Data(['nfw']); inv = A.H.inventory().set_index('cluster'); hs = R.arrays(Dt, inv, 'nfw', dict(rmin=0.1)); L = Dt.C('nfw', 0)[..., 0]; d = A.load(); rows = []
for i, n in enumerate(Dt.names):
    if not hs['on'][i]: continue
    Q = [hs['Q'][k, i, ..., 0] for k in range(3)]; ll = -0.5 * (Q[0] - 1.6 * 0.8 * Q[1] + 0.64 * Q[2]) + 0.0; ll = -0.5 * (Q[0] - 2 * 0.8 * Q[1] + 0.64 * Q[2]) + np.where(np.isfinite(L[i]), L[i], -1e9)
    iM, iy = np.unravel_index(np.nanargmax(ll), ll.shape); p = A.prof(d, A.MAP[n], 0.05, 1.0); D = A.build(p); mb = A.baryons(n, p, D); z = Dt.z[i]; pp = P.from_M200_c(P.MODELS['nfw'], mf.GM[iM], 10 ** mf.GY['c'][iy], None, z)
    r = D['r']; Mm = P.MODELS['nfw'].mass3d(r, pp) + mb; pr = d[d.Name == A.MAP[n]].copy(); pr['rc'] = 0.5 * (pr.Rin + pr.Rout); pr = pr.sort_values('rc'); pr = pr[(pr.Mg > 0)]
    for R0 in (0.1, 0.2, 0.4, 0.7):
        if pr.rc.min() <= R0 <= pr.rc.max(): rows.append(dict(cluster=n, r=R0, ratio=np.interp(R0, pr.rc, pr.Mg) / np.interp(R0, r, Mm)))
D = pd.DataFrame(rows)
for r0, g in D.groupby('r'): print(f'r={r0*1000:.0f} kpc  n={len(g)}  median ACCEPT Mgrav / model M = {g.ratio.median():.2f}  (16-84: {g.ratio.quantile(.16):.2f}-{g.ratio.quantile(.84):.2f})')
