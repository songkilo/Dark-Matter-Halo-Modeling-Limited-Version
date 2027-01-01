"""Per-cluster NFW r_-2 from X-ray HSE alone vs WL+SL alone vs joint (flat priors on the common grid, b marginal ln(1-b)~N(ln0.8,0.2^2)). python xonly.py"""
import numpy as np, pandas as pd, hse_lib as H, hse_fit as F, multi_fit as MF, mf
from lib import P
Dt = MF.Data(['nfw']); inv = H.inventory(); L = Dt.C('nfw', 0)[..., 0]; import sys; RMIN = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0; hs = F.hse_arrays(Dt, inv, 'nfw', dict(rmin=RMIN)); rng = np.random.default_rng(3)
mu, sg = np.log(0.8), 0.2; GM = mf.GM; gy = mf.GY['c']; rows = []
def q(w, x):
    w = w.ravel() / w.sum(); o = np.argsort(x.ravel()); c = np.cumsum(w[o]); xs = x.ravel()[o]; return [float(np.interp(p, c, xs)) for p in (0.16, 0.5, 0.84)]
for i, n in enumerate(Dt.names):
    r200 = (3 * 10 ** GM / (4 * np.pi * 200 * P.rho_crit(Dt.z[i]))) ** (1 / 3) * 1000; lrm2 = np.log(r200)[:, None] - gy[None] * np.log(10)
    lw = L[i] - np.nanmax(L[i][np.isfinite(L[i])]); ww = np.exp(np.where(np.isfinite(lw), lw, -1e9)); row = dict(cluster=n, relaxed=bool(inv[inv.cluster == n].relaxed.iloc[0]), merger=bool(inv[inv.cluster == n].merger.iloc[0]))
    row['wlsl'] = [np.exp(v) for v in q(ww, lrm2)]
    if hs['A2'][i] > 0:
        A0, A1, A2 = hs['A0'][i, ..., 0], hs['A1'][i, ..., 0], hs['A2'][i]; Am = A1 - mu * A2; qd = A0 - 2 * mu * A1 + mu ** 2 * A2 - sg ** 2 * Am ** 2 / (1 + sg ** 2 * A2)
        wh = np.exp(-0.5 * (qd - np.nanmin(qd))); wh = np.where(np.isfinite(L[i]), wh, 0)
        row['x'] = [np.exp(v) for v in q(wh, lrm2)]; row['joint'] = [np.exp(v) for v in q(wh * ww, lrm2)]
        row['dlnr'] = np.log(row['x'][1] / row['wlsl'][1]); row['sig_x'] = 0.5 * np.log(row['x'][2] / row['x'][0]); row['sig_w'] = 0.5 * np.log(row['wlsl'][2] / row['wlsl'][0])
    rows.append(row)
D = pd.DataFrame(rows); pd.set_option('display.width', 250); f = lambda v: f'{v[1]:.0f} [{v[0]:.0f},{v[2]:.0f}]' if isinstance(v, list) else ''
T = pd.DataFrame(dict(cluster=D.cluster, relaxed=D.relaxed, merger=D.merger, wlsl=D.wlsl.map(f), xray=D.x.map(f) if 'x' in D else '', joint=D.joint.map(f)))
T.to_csv(H.OUTD / f'rm2_per_cluster_rmin{RMIN:g}.csv', index=False); print(T.to_string())
d = D.dropna(subset=['dlnr']); 
for nm, s in (('all', d), ('relaxed', d[d.relaxed]), ('non-relaxed', d[~d.relaxed])):
    sg2 = s.sig_x ** 2 + s.sig_w ** 2; w = 1 / sg2; m = (s.dlnr * w).sum() / w.sum(); e = 1 / np.sqrt(w.sum()); print(nm, len(s), f'ln(r_-2 X / r_-2 WLSL) wmean {m:.2f} +- {e:.2f} (ratio {np.exp(m):.2f}); median {np.exp(s.dlnr.median()):.2f}; chi2/dof {((s.dlnr - m) ** 2 * w).sum() / (len(s) - 1):.1f}; median r_-2 X {np.median([v[1] for v in s.x]):.0f}, WLSL {np.median([v[1] for v in s.wlsl]):.0f} kpc')
