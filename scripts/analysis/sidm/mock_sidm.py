"""SIDM mock calibration. python mock_sidm.py cube <sigma_over_m> <rep0> <rep1> [nsteps]   (truth drawn from WL-constrained D19-consistent forward pool; data generated on the grid cubes with SIDM truth, linear in log sigma/m_eff)
                         pool <sph_g10|tri_g10> <sel> <rep0> <rep1> [nsteps]    (existing forward NFW-null / selected-triaxial pools from cm_sel.py: CDM truth)
Fits per rep: SIDM (free-c and D19 c prior) + NFW (same priors) -> outputs/analysis/sidm/mock_<tag>_<r0>_<r1>.csv"""
import sys, time, pickle; import sidm_fit as SF
import numpy as np, pandas as pd, lib, mf, cmprior as CM, multi_fit as MF
from lib import T
def cube_pools(Dt, hyp):
    """per-cluster weights over (iM,ic): WL(NFW) likelihood x M-pop x D19(0.16 dex); returns list of [nM,ny] prob arrays"""
    out = []; gy = mf.GY['c']
    for i in range(Dt.N):
        L = Dt.Lwl['nfw'][i][..., 0]; lc = CM.logc_d19(Dt.z[i]); lp = L - L[np.isfinite(L)].max() - 0.5 * ((mf.GM[:, None] - hyp[0]) / hyp[1]) ** 2 - 0.5 * ((gy[None] - lc[:, None]) / 0.16) ** 2
        lp[~np.isfinite(L)] = -np.inf; p = np.exp(lp - lp.max()); out.append(p / p.sum())
    return out
def interp_s(arr, ls, axis):
    """linear interpolation of cube arr along sidm shape axis at ls (log10 sigma/m_eff)"""
    t = np.clip((ls - SF.GSS[0]) / (SF.GSS[1] - SF.GSS[0]), 0, len(SF.GSS) - 1 - 1e-9); k = int(t); f = t - k
    return (1 - f) * np.take(arr, k, axis=axis) + f * np.take(arr, k + 1, axis=axis)
def gen_cube(Dt, pools, sm, rng):
    N = Dt.N; g, dvs, th_obs = [], {}, {}; nm = 'sidm'; ok_ = {}
    for i in range(N):
        n = Dt.names[i]; p = pools[i]
        for _ in range(200):
            iM, ic = np.unravel_index(rng.choice(p.size, p=p.ravel()), p.shape); v = rng.choice(25, p=lib.WV)
            if sm > 0:
                ls = np.log10(sm); PR = interp_s(Dt.Dm[nm][i]['PR'][iM, ic], ls, 0); TB = interp_s(Dt.TB[nm][i][iM, ic], ls, 0)         # PR [ns,5,nb]-> after take [5,nb]; TB [ns,2,25]
                TM = interp_s(Dt.TM[nm][n][iM, ic], ls, 0) if n in Dt.TM[nm] else None
            else:
                PR = Dt.Dm['nfw'][i]['PR'][iM, ic, 0]; TB = Dt.TB['nfw'][i][iM, ic, 0]; TM = Dt.TM['nfw'][n][iM, ic, 0] if n in Dt.TM['nfw'] else None
            if np.all(np.isfinite(PR[2])) and TB[0, 12] > 0: break
        C = Dt.Dm['nfw'][i]['C']; g.append(PR[2].astype(float) * (1 + 0.055 * rng.standard_normal()) + rng.multivariate_normal(np.zeros(len(PR[2])), C))
        if TM is not None: okm, d0, Cm = MF.datacov(MF.BYNAME[n]); dvs[i] = TM[0, v][okm].astype(float) + rng.multivariate_normal(np.zeros(len(d0)), Cm)
        else: e = float(Dt.Dm['nfw'][i]['thE'][1]); th = float(TB[0, v]); th_obs[i] = th + np.sqrt(e ** 2 + (lib.SIG_MOD * th) ** 2) * rng.standard_normal()
    return g, dvs, th_obs
def gen_pool(Dt, pools, sel, rng):
    g, dvs, th_obs = [], {}, {}; tmin = min(p['th0'] for p in pools)
    for i in range(Dt.N):
        P_ = pools[i]; th = P_['TH']; ok = th > 0
        if sel == 'ge':
            w = ((th >= P_['th0']) & ok).astype(float)
            if w.sum() < 5: w = np.zeros(len(th)); w[np.argsort(th)[-30:]] = 1.0
        else: w = ok.astype(float)
        j = rng.choice(len(w), p=w / w.sum()); g.append(P_['PR'][j] * (1 + 0.055 * rng.standard_normal()) + rng.multivariate_normal(np.zeros(P_['PR'].shape[1]), P_['C']))
        n = Dt.names[i]
        if i in Dt.multi: okm, d0, Cm = MF.datacov(MF.BYNAME[n]); dvs[i] = P_['KV'][j].astype(float) + rng.multivariate_normal(np.zeros(len(d0)), Cm)
        else: s_ = np.sqrt(P_['e0'] ** 2 + (lib.SIG_MOD * P_['th0']) ** 2); th_obs[i] = th[j] + s_ * rng.standard_normal()
    return g, dvs, th_obs
def like(Dt, g, dvs, th_obs):
    Ls = {}
    for m in ('nfw', 'sidm'):
        row = []
        for i in range(Dt.N):
            n = Dt.names[i]
            if i in dvs: sl = Dt.sl(m, i, 0, dvec=dvs[i]) if False else Dt.sl(m, i, 0, dvec=dvs[i])
            else:
                o = Dt.Dm[m][i]['thE']; o2 = np.array(o, float).copy(); o2[0] = th_obs[i]; Dt.Dm[m][i]['thE'] = o2; sl = Dt.sl(m, i, 0); Dt.Dm[m][i]['thE'] = o
            row.append(lib.wl_loglike(Dt.Dm[m][i], g[i]) + sl)
        Ls[m] = np.array(row)
    return Ls
def fit_both(Dt, Ls, rep, ns):
    rows = []; z = Dt.z
    for prior in ('free', 'd19'):
        h = SF.HS(z, Ls['sidm'], None, prior); ch, tau = SF.fit(h, 900 + rep, nw=32, nsteps=ns, burn=ns // 3); flat = ch.reshape(-1, ch.shape[-1]); el, pk, _ = mf.loo_pointwise(h, flat, ndraw=300, seed=rep)
        hn = mf.Hier('nfw', z, Ls['nfw'], False) if prior == 'free' else CM.HCM('nfw', z, Ls['nfw'], 0.16); chn, lp, tn = mf.run_emcee(hn, 700 + rep, nw=24, nsteps=ns, burn=ns // 3); fn = chn.reshape(-1, chn.shape[-1]); eln, pkn, _ = mf.loo_pointwise(hn, fn, ndraw=300, seed=rep)
        d = el - eln; r = SF.summ(flat, h.names); r.update(prior=prior, dELPD=float(d.sum()), dELPD_se=float(np.sqrt(len(d) * d.var(ddof=1))), kmax=float(max(pk.max(), pkn.max()))); rows.append(r)
    return rows
if __name__ == '__main__':
    mode = sys.argv[1]; Dt = SF.SData('sidm')
    if mode == 'cube':
        sm, r0, r1 = float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); ns = int(sys.argv[5]) if len(sys.argv) > 5 else 1800; tag = f'cube_sm{sm:g}'
        import json; hyp = (json.load(open(MF.OUTD / 'cm_cm16.json'))['models']['nfw']['muM'][1], 0.4); pools = cube_pools(Dt, hyp)
    else:
        kind, sel, r0, r1 = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]); ns = int(sys.argv[6]) if len(sys.argv) > 6 else 1800; tag = f'pool_{kind}_{sel}'; sm = 0.0
        pools = pickle.load(open(MF.CAC / f'cmsel_pool_{kind}.pkl', 'rb'))
    rows = []; t0 = time.time()
    for rep in range(r0, r1):
        rng = np.random.default_rng(4242 + 97 * rep + int(1000 * sm) + sum(map(ord, tag)))
        g, dvs, th_obs = gen_cube(Dt, pools, sm, rng) if mode == 'cube' else gen_pool(Dt, pools, sel, rng)
        Ls = like(Dt, g, dvs, th_obs)
        for r in fit_both(Dt, Ls, rep, ns): r.update(truth=sm, tag=tag, rep=rep); rows.append(r)
        print(tag, rep, [(r['prior'], round(r['ul95'], 3), round(r['dELPD'], 1)) for r in rows[-2:]], f'{time.time()-t0:.0f}s', flush=True)
        pd.DataFrame(rows).to_csv(SF.OUTD / f'mock_{tag}_{r0}_{r1}.csv', index=False)
