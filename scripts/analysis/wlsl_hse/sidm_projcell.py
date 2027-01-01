"""SIDM limit with projected temperatures, without the 0.5-1.3 cap of robustness/audit_fits.py.
Projection factors = projcell.py rho cube (NFW family) at each cluster's best-fitting cell of WL+SL+X-ray (f = 0.85); T and its error are divided by them.
python sidm_projcell.py lnl <spec|ew>    gain in ln L of T(r) per cluster, per-cell projection vs baseline (gNFW)
python sidm_projcell.py gnfw <spec|ew>   check: same fixed factors in the gNFW fit, to compare with rfit_projcell_<mode>_gnfw.json
python sidm_projcell.py sidm <spec|ew>   -> outputs/analysis/robustness/projcell_<mode>_sidm.json"""
import sys, json, numpy as np, pandas as pd, acc_lib as A, projcell as PC, res_fit as R, multi_fit as MF, mf
sys.path.insert(0, str(A.ROOT / 'scripts/analysis/robustness')); sys.path.insert(0, str(A.ROOT / 'scripts/analysis/sidm'))
import audit_fits as AF
FB = 0.85
def lnt(q, i, f=FB): return q['c0'][i] - 0.5 * (q['Q'][0, i] - 2 * f * q['Q'][1, i] + f * f * q['Q'][2, i])
def patch(mode, inv):
    Dt = MF.Data(['nfw']); q = PC.arrays(mode)(Dt, inv, 'nfw', {}); L = Dt.C('nfw', int(A.SALP)); tab = {}; d = A.load()
    for i, n in enumerate(Dt.names):
        if not q['on'][i]: continue
        t = np.where(np.isfinite(L[i]), L[i], -np.inf).reshape(q['Q'].shape[2:]) + lnt(q, i); c = np.unravel_index(np.nanargmax(t), t.shape)
        rho = np.load(A.CAC / f'{mf.F(n)}__nfw__rho_{mode}.npz')['rho'].astype(float)[c]; tab[A.MAP[n]] = pd.Series(np.clip(rho, *PC.CLIP), index=A.prof(d, A.MAP[n], 0.05, 1.0).index)
    orig = A.prof
    def prof(dd, acc, rmin=0.05, rmax=None):
        p = orig(dd, acc, rmin, rmax)
        if acc in tab and p.index.isin(tab[acc].index).all(): r = tab[acc].reindex(p.index).values; p = p.copy(); p['Tx'] = p.Tx / r; p['Txe'] = p.Txe / r
        return p
    A.prof = prof; print(mode, 'factors:', len(tab), 'clusters, range %.2f-%.2f, bins outside 0.5-1.3: %d of %d' % (min(t.min() for t in tab.values()), max(t.max() for t in tab.values()), sum(((t < .5) | (t > 1.3)).sum() for t in tab.values()), sum(map(len, tab.values()))), flush=True)
if __name__ == '__main__':
    job, mode = sys.argv[1:3]; inv = A.H.inventory().set_index('cluster')
    if job == 'lnl':
        Dt = MF.Data(['gnfw']); L = Dt.C('gnfw', int(A.SALP)); b = R.arrays(Dt, inv, 'gnfw', {}); p = PC.arrays(mode)(Dt, inv, 'gnfw', {}); dT = []; dA = []
        for i in np.nonzero(b['on'])[0]:
            Li = np.where(np.isfinite(L[i]), L[i], -np.inf).reshape(b['Q'].shape[2:]); v = []
            for q in (b, p):
                T = np.array([lnt(q, i, f) for f in np.linspace(0.5, 1.2, 36)]); J = T + Li; k = np.unravel_index(np.nanargmax(J), J.shape); v.append((T[k], J[k]))
            dT.append(v[1][0] - v[0][0]); dA.append(v[1][1] - v[0][1])
        print(mode, 'sum dlnL(T) %.1f, sum dlnL(all) %.1f, improved %d of %d, largest %.1f' % (sum(dT), sum(dA), sum(x > 0 for x in dA), len(dA), max(dA)), np.round(dA, 1))
    else:
        patch(mode, inv)
        if job == 'gnfw': AF.fit5(MF.Data(['gnfw']), inv, f'projcell_{mode}_check', {}, ['gnfw'], nj=2)
        else: AF.sidm_task(f'projcell_{mode}')
