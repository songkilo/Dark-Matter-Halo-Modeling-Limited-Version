"""Per-cluster gNFW gamma of the Tier B joint fit vs Newman+13b (Paper II, stellar-kinematics + lensing DM slope) for the clusters in common.
flat = uniform prior on the (log M, y, gamma) grid, individual fits; hier = hierarchical posterior (rfit_base draws). -> outputs/analysis/wlsl_hse/newman_common.csv"""
import numpy as np, pandas as pd, res_fit as RF, acc_lib as A, mf, multi_fit as MF
N13 = {'Abell 383': (0.37, 0.25, 0.23), 'Abell 963': (0.50, 0.27, 0.30), 'A2390': (0.82, 0.13, 0.18)}   # Newman+13b Table (beta_DM, +, -)
Dt = MF.Data(['gnfw']); inv = A.H.inventory().set_index('cluster'); L = Dt.C('gnfw', 0); hs = RF.arrays(Dt, inv, 'gnfw', {}); h = RF.HierR('gnfw', Dt.z, L, hs); gs = h.gs
def q(p): c = np.cumsum(p) / p.sum(); return np.interp([.16, .5, .84], c, gs + 0.5 * (gs[1] - gs[0]))      # upper edge of each cell
flat = np.load(A.CAC / 'rfit_base.npz')['flat'].astype(float); rng = np.random.default_rng(0); dr = flat[rng.choice(len(flat), 200, replace=False)]
fz0 = h.hse_factor(dict(b0=0.2, sigb=0.2))[0]; H = np.zeros((h.N, len(gs)))
for th in dr:
    d = h._d(th); fz = h.hse_factor(d)[0]; g = mf.pop_w
    for n in N13:
        i = list(Dt.names).index(n); p = np.einsum('mys,m,y->s', h.E[i] * fz[i], g(mf.GM, d['muM'], d['sM']), g(h.gy, d['a'], d['sig'])) * g(gs, d['s0'], d['ss']); H[i] += p / p.sum()
R = []
for n, (v, up, lo) in N13.items():
    i = list(Dt.names).index(n)
    for tag, p in (('WL+SL flat', h.E[i].sum((0, 1))), ('joint flat', (h.E[i] * fz0[i]).sum((0, 1))), ('joint hier', H[i])):
        a = q(p); s = np.hypot(a[1] - a[0] if a[1] > v else a[2] - a[1], up if a[1] > v else lo); R.append(dict(cluster=n, fit=tag, g16=a[0], g=a[1], g84=a[2], newman=v, nsig=(a[1] - v) / s, xray=bool(hs['on'][i])))
t = pd.DataFrame(R).round(2); t.to_csv(A.OUTD / 'newman_common.csv', index=False); print(t.to_string())
