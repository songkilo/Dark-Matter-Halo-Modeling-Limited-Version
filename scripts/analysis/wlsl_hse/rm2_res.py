"""Per-cluster NFW r_-2: resolved-T(r) X-ray alone vs WL+SL alone vs joint (flat grid priors, ln f ~ N(ln 0.8, 0.2^2)). python rm2_res.py [rmin]"""
import sys, numpy as np, pandas as pd, res_fit as R, multi_fit as MF, acc_lib as A, mf
from lib import P
from scipy.special import logsumexp
RMIN = float(sys.argv[1]) if len(sys.argv) > 1 else 0.05
Dt = MF.Data(['nfw']); inv = A.H.inventory().set_index('cluster'); hs = R.arrays(Dt, inv, 'nfw', dict(rmin=RMIN)); L = Dt.C('nfw', 0)[..., 0]; GM = mf.GM; gy = mf.GY['c']
f = np.clip(np.exp(np.log(0.8) + 0.2 * R.GH), 0.05, 1.6); rows = []
def q(w, x):
    w = w.ravel() / w.sum(); o = np.argsort(x.ravel()); c = np.cumsum(w[o]); xs = x.ravel()[o]; return [float(np.interp(p, c, xs)) for p in (0.16, 0.5, 0.84)]
for i, n in enumerate(Dt.names):
    r200 = (3 * 10 ** GM / (4 * np.pi * 200 * P.rho_crit(Dt.z[i]))) ** (1 / 3) * 1000; lrm2 = np.log(r200)[:, None] - gy[None] * np.log(10)
    lw = L[i] - np.nanmax(L[i][np.isfinite(L[i])]); ww = np.exp(np.where(np.isfinite(lw), lw, -1e9)); row = dict(cluster=n, relaxed=bool(inv.loc[n].relaxed), merger=bool(inv.loc[n].merger)); row['wlsl'] = [float(np.exp(v)) for v in q(ww, lrm2)]
    if hs['on'][i]:
        Q0, Q1, Q2 = [hs['Q'][k, i, ..., 0] for k in range(3)]; ll = logsumexp(-0.5 * (Q0[..., None] - 2 * f * Q1[..., None] + f ** 2 * Q2[..., None]), axis=-1); wh = np.exp(ll - np.nanmax(ll)); wh = np.where(np.isfinite(L[i]), wh, 0)
        row['x'] = [float(np.exp(v)) for v in q(wh, lrm2)]; row['joint'] = [float(np.exp(v)) for v in q(wh * ww, lrm2)]; row['dlnr'] = np.log(row['x'][1] / row['wlsl'][1]); row['sig'] = np.hypot(0.5 * np.log(row['x'][2] / row['x'][0]), 0.5 * np.log(row['wlsl'][2] / row['wlsl'][0]))
    rows.append(row)
D = pd.DataFrame(rows); fm = lambda v: f'{v[1]:.0f} [{v[0]:.0f},{v[2]:.0f}]' if isinstance(v, list) else ''
T = pd.DataFrame(dict(cluster=D.cluster, relaxed=D.relaxed, merger=D.merger, wlsl=D.wlsl.map(fm), xray=D.x.map(fm), joint=D.joint.map(fm))); T.to_csv(A.OUTD / f'rm2_res_rmin{RMIN:g}.csv', index=False); print(T.to_string())
d = D.dropna(subset=['dlnr'])
for nm, s in (('all', d), ('relaxed', d[d.relaxed]), ('non-relaxed', d[~d.relaxed])):
    w = 1 / s.sig ** 2; m = (s.dlnr * w).sum() / w.sum(); print(nm, len(s), f'ln(r_-2 X/WLSL) wmean {m:.2f} +- {1/np.sqrt(w.sum()):.2f} (ratio {np.exp(m):.2f}); median ratio {np.exp(s.dlnr.median()):.2f}; chi2/dof {((s.dlnr-m)**2*w).sum()/(len(s)-1):.1f}; median r_-2 X {np.median([v[1] for v in s.x]):.0f} WLSL {np.median([v[1] for v in s.wlsl]):.0f} kpc')
