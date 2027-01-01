"""Check linear (E-space) interpolation of per-cluster WL likelihood over the 0.05 dex a_WL grid.
Exact lnL recomputed at grid midpoints (awl.cube_awl with XG replaced) vs midpoint of the E-space linear interpolant of cubes_awl.npz.
Writes outputs/mainfit/awl_interp_check.csv."""
import sys, numpy as np, pandas as pd
sys.path.insert(0, 'scripts/mainfit')
import awl, mf
d = np.load(mf.OUT / 'cubes_awl.npz', allow_pickle=True); names = list(d['names']); cubes = d['cubes'].item(); XG = awl.XG
rng = np.random.default_rng(1); pick = [names[i] for i in rng.choice(len(names), 4, replace=False)]
mid = (XG[:-1] + XG[1:]) / 2; rows = []
for nm in pick:
    cl = mf.load_cluster(nm); i0 = names.index(nm)
    for model in ['nfw', 'beta', 'gnfw']:
        awl.XG = mid; Lx = awl.cube_awl(cl, model)           # exact at midpoints [nmid, M, y, s]
        Ln = cubes[model]['L'][i0]                           # nodes [nA, M, y, s]
        mx = Ln.max(); E = np.exp(Ln - mx); Ei = 0.5 * (E[:-1] + E[1:]); Li = np.log(np.maximum(Ei, 1e-300)) + mx
        Ei2 = np.exp(Li - mx)
        # quadratic (4-pt cubic-Lagrange) interpolant in ln L for comparison is unnecessary; report E-space linear error
        m = np.isfinite(Lx) & (Lx > mx - 10) & np.isfinite(Li)
        err = np.abs(Li - Lx)[m]
        # cluster-marginalised (flat over grid) lnL at each midpoint
        ms = lambda L: np.log(np.sum(np.exp(L - mx), axis=(1, 2, 3)) + 1e-300) + mx
        em = np.abs(ms(np.where(np.isfinite(Lx), Lx, -np.inf)) - ms(np.where(np.isfinite(Li), Li, -np.inf)))
        rows.append(dict(cluster=nm, model=model, max_dlnL_within10=err.max(), med=np.median(err), max_dlnL_marg=em.max()))
        print(rows[-1], flush=True)
awl.XG = XG
df = pd.DataFrame(rows); df.to_csv(mf.OUT / 'awl_interp_check.csv', index=False); print(df[['max_dlnL_within10', 'max_dlnL_marg']].max())
