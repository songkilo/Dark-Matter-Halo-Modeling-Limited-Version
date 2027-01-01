"""Forward NFW-null check of the HSE term (posterior-predictive). Truth halos = NFW draws from the WL+SL(+population) posterior of each cluster; HSE data regenerated as
polytropic-gas HSE -> single-beta fit -> M_HSE (the SAME estimator as the real data, incl. its inner-mass artefact), x (1-b_i), + noise ~ real covariance. WL+SL likelihood grids are the real ones.
Refits gNFW (WL+SL+HSE). python mock_hse.py <rep0> <rep1> [relaxedonly 0/1] [rmin_Mpc]   -> outputs/analysis/wlsl_hse/mock_<tag>.csv"""
import sys, warnings; import hse_lib as H; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, mf, lib, multi_fit as MF, hse_fit as F, beta_artefact as BA
from lib import P
r0, r1 = int(sys.argv[1]), int(sys.argv[2]); rel = len(sys.argv) > 3 and sys.argv[3] == '1'; rmin = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0; tag = f"{'rel' if rel else 'all'}_rmin{rmin:g}_{r0}_{r1}"
Dt = MF.Data(['nfw', 'gnfw']); inv = H.inventory(); Ln = Dt.C('nfw', 0)[..., 0]; Lg = Dt.C('gnfw', 0); GM = mf.GM; gy = mf.GY['c']
h0 = mf.Hier('nfw', Dt.z, Dt.C('nfw', 0), False); ch, lp, tau = mf.run_emcee(h0, 5, nw=40, nsteps=2500, burn=800); th = np.median(ch.reshape(-1, ch.shape[-1]), 0); hy = dict(zip(h0.names, th)); print('NFW WL+SL hyper', {k: round(float(v), 2) for k, v in hy.items()}, flush=True)
dat = {}; real = {}
for i, n in enumerate(Dt.names):
    r = inv[inv.cluster == n].iloc[0]
    if r.has_x and not (rel and not r.relaxed): dat[i] = H.build_data(r, 'dec'); real[i] = r
w = {}
for i in dat:
    pri = np.exp(-0.5 * ((GM[:, None] - hy['muM']) / hy['sM']) ** 2 - 0.5 * ((gy[None] - hy['a']) / hy['sig']) ** 2); lw = Ln[i] - np.nanmax(Ln[i][np.isfinite(Ln[i])]); p = np.exp(np.where(np.isfinite(lw), lw, -1e9)) * pri; w[i] = p.ravel() / p.sum()
rows = []
for rep in range(r0, r1):
    rng = np.random.default_rng(900 + rep); hs = {'A0': np.zeros((Dt.N,) + Lg.shape[1:]), 'A1': np.zeros((Dt.N,) + Lg.shape[1:]), 'A2': np.zeros(Dt.N), 'c0': np.zeros(Dt.N)}
    mg = np.load(H.CAC / f'{mf.F(Dt.names[0])}__gnfw__hse.npz')['lnM'].shape; sel = H.RADII > rmin + 1e-9
    for i in dat:
        idx = rng.choice(w[i].size, p=w[i]); iM, iy = np.unravel_index(idx, (len(GM), len(gy))); M200 = 10 ** (GM[iM] + 0.05 * rng.uniform(-1, 1)); c = 10 ** (gy[iy] + 0.0325 * rng.uniform(-1, 1))
        rs, rc, beta, Tx, o = BA.run(M200, c, float(Dt.z[i]), r500=dat[i]['r500']); Mt = BA.run.Mt; mb = np.load(H.CAC / f'{mf.F(Dt.names[i])}__gnfw__hse.npz')['mbar']; Mh = o['dec'] * Mt + mb
        bi = np.clip(rng.normal(0.15, 0.15), -0.3, 0.7); C = dat[i]['C']; d = np.log(Mh) + np.log(1 - bi) + rng.multivariate_normal(np.zeros(len(Mh)), C)
        lnM = np.load(H.CAC / f'{mf.F(Dt.names[i])}__gnfw__hse.npz')['lnM'].astype(float); Cs = C[np.ix_(sel, sel)]; Ci = np.linalg.inv(Cs); u = d[sel] - lnM[..., sel]; u = np.where(np.isfinite(u), u, 1e3)
        hs['A0'][i] = np.einsum('...i,ij,...j->...', u, Ci, u); hs['A1'][i] = u @ Ci.sum(1); hs['A2'][i] = Ci.sum(); hs['c0'][i] = -0.5 * np.linalg.slogdet(Cs)[1] - 0.5 * sel.sum() * np.log(2 * np.pi)
    h = F.HierH('gnfw', Dt.z, Lg, hs); ch, lp, tau = mf.run_emcee(h, 700 + rep, nw=40, nsteps=3000, burn=1000); flat = ch.reshape(-1, ch.shape[-1]).astype(float); ps = F.popstats('gnfw', h.names, flat, float(np.median(Dt.z)))
    rows.append(dict(rep=rep, g16=ps['gamma'][0], gam=ps['gamma'][1], g84=ps['gamma'][2], rm2=ps['rm2'][1], rs=ps['rs'][1], b0=float(np.median(flat[:, h.names.index('b0')]))))
    print(tag, {k: round(v, 2) for k, v in rows[-1].items()}, flush=True); pd.DataFrame(rows).to_csv(H.OUTD / f'mock_{tag}.csv', index=False)
