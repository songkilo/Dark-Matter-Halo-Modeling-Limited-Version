"""Projection of the ACCEPT temperature: factors rho_i = T_proj(annulus i)/T_3D(r_i) from a forward model (NFW+gas, HSE with f=0.85) for each cluster.
T_proj = emission-weighted along the LOS with weight w = n^2 T^(-3/4) ('spectroscopic-like', Mazzotta+04) or n^2 T^(1/2) ('emission-weighted'); annulus averaged with the projected emission.
Used by patching acc_lib.prof: data T and Te are divided by rho_i (equivalent to projecting the model), G cubes unchanged. python projT.py -> outputs/analysis/robustness_proj.csv"""
import sys, json, pathlib, warnings; warnings.filterwarnings('ignore')
HERE = pathlib.Path(__file__).parent; ROOT = HERE.parents[2]; sys.path.insert(0, str(ROOT / 'scripts/analysis/wlsl_hse'))
import numpy as np, pandas as pd, acc_lib as A, mf, hse_lib as H
from lib import P
def rho_factors(name, acc, mode='spec', f=0.85, logc=0.67, d=None):
    d = A.load() if d is None else d; p = A.prof(d, acc, 0.05, 1.0); D = A.build(p); r_i, ne_i = D['r'], D['ne']
    pa = d[(d.Name == acc)]; pa = pa[(pa.nel > 0)].sort_values('Rin'); rr = 0.5 * (pa.Rin + pa.Rout).values; nn = pa.nel.values; lr, ln = np.log(rr), np.log(nn)
    sl_out = np.clip(np.polyfit(lr[-4:], ln[-4:], 1)[0], -4.5, -1.5); sl_in = np.clip(np.polyfit(lr[:3], ln[:3], 1)[0], -1.5, 0.0)
    R = np.geomspace(0.003, 5.0, 900); lR = np.log(R)
    lnR = np.where(lR < lr[0], ln[0] + sl_in * (lR - lr[0]), np.where(lR > lr[-1], ln[-1] + sl_out * (lR - lr[-1]), np.interp(lR, lr, ln))); n = np.exp(lnR)   # ne cm^-3
    cl = mf.load_cluster(name); c = json.load(open(ROOT / f'outputs/dm_isolation/components_{mf.F(name)}_v2.json')); lM = c['logM200_dm_ref']
    rho_s, r_s = P.from_M200_c(P.NFW, lM, 10 ** logc, None, cl.z); x = R / r_s; Mdm = 4 * np.pi * rho_s * r_s ** 3 * (np.log(1 + x) - x / (1 + x))
    import hse_mass as HM
    mg = np.interp(R, *cl.gas_m3)
    Mt = Mdm + mg; ng = A.NG_NE * n
    integ = ng * Mt / (H.K_HSE * R ** 2); cum = np.concatenate([[0], np.cumsum(0.5 * (integ[1:] + integ[:-1]) * np.diff(R))]); tail = cum[-1] - cum
    Tout = 0.5 * float(np.average(p.Tx.values[-3:])); T3 = (ng[-1] * Tout + f * tail) / ng
    wf = (lambda n_, T_: n_ ** 2 * T_ ** -0.75) if mode == 'spec' else (lambda n_, T_: n_ ** 2 * T_ ** 0.5)
    l = np.geomspace(1e-3, 5.0, 500); Tp = []; Wp = []
    Rg = np.geomspace(R[0], 4.0, 220)
    for Rp in Rg:
        rl = np.sqrt(Rp ** 2 + l ** 2); nl = np.exp(np.interp(np.log(rl), lR, lnR)); Tl = np.interp(rl, R, T3); w = wf(nl, Tl); I0 = np.trapezoid(w, l); Tp.append(np.trapezoid(w * Tl, l) / I0); Wp.append(I0)
    Tp, Wp = np.array(Tp), np.array(Wp); out = []
    for a, b, ri in zip(pa.Rin.values, pa.Rout.values, None or [None] * len(pa)): pass
    res = {}
    for rin, rout in zip(p.Rin.values, p.Rout.values):
        m = (Rg >= rin) & (Rg <= rout); wgt = Wp[m] * Rg[m]; Tm = np.sum(Tp[m] * wgt) / np.sum(wgt) if m.sum() > 1 else float(np.interp(0.5 * (rin + rout), Rg, Tp)); res[(rin, rout)] = Tm
    rho = np.array([res[(a, b)] for a, b in zip(p.Rin.values, p.Rout.values)]) / np.interp(r_i, R, T3)
    return p.rc.values, rho
if __name__ == '__main__':
    inv = A.H.inventory().set_index('cluster'); d = A.load(); rows = []
    for mode in ('spec', 'ew'):
        for n, acc in A.MAP.items():
            if n not in inv.index or not inv.loc[n].sl: continue
            r, rho = rho_factors(n, acc, mode, d=d); rows += [dict(mode=mode, cluster=n, r=a, rho=b) for a, b in zip(r, rho)]
    t = pd.DataFrame(rows); t.to_csv(ROOT / 'outputs/analysis/robustness_proj.csv', index=False)
    print(t.groupby('mode').rho.describe()[['min', '25%', '50%', '75%', 'max']].round(3))
    print(t[t['mode'] == 'spec'].assign(rb=lambda x: pd.cut(x.r, [0, .1, .2, .4, .7, 1.1])).groupby('rb').rho.median().round(3))
