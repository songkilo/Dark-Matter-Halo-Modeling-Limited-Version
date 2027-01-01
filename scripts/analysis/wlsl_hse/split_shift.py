"""Does the lensing/X-ray gamma shift come from disturbed clusters? python split_shift.py <tag> [nsteps]
tags: all | relaxed | unrelaxed (inventory flag, K0 < 100) | merger | nomerger | loo<k> (drop k-th X-ray cluster) | perm<k> (random 7/10 split of the 17 X-ray clusters: set A = 7, B = 10, both fitted)
suffix _spec | _ew: ACCEPT T forward-projected as in robustness/projT.py; suffix _cspec | _cew: projection per grid cell (projcell.py); suffix _r100: X-ray bins >= 100 kpc; suffix _cal: T -> T^0.889 (Chandra to XMM scale, Schellenberger+15); suffix _rm5: X-ray bins <= 0.5 Mpc; suffix _slM: Abell 2390 with the multi-radius model of sl_extra.py; _slD: Abell 1201 and Abell 963 without SL; _slMD: both
      multi | single (multi-radius SL model or single Einstein radius); relmulti, relsingle, unrmulti, unrsingle (crossed with relaxed)
Only the 17 clusters with T(r) are used, in BOTH fits (WL+SL and WL+SL+X-ray), real data, same grids and priors as res_fit base. -> split_<tag>.json"""
import sys, json, time, numpy as np, acc_lib as A, mf, multi_fit as MF, res_fit as R, hse_fit as F
def fit(idx, seed, ns):
    idx = np.asarray(idx); o = {'n': len(idx)}
    for k in ('wlsl', 'joint'):
        h = mf.Hier('gnfw', Dt.z[idx], L[idx], False) if k == 'wlsl' else R.HierR('gnfw', Dt.z[idx], L[idx], dict(Q=hs['Q'][:, idx], c0=hs['c0'][idx], on=hs['on'][idx]))
        ch, lp, tau = mf.run_emcee(h, 4000 + seed, nw=24, nsteps=ns, burn=ns // 3); fl = ch.reshape(-1, ch.shape[-1]).astype(float); p = F.popstats('gnfw', h.names, fl, z0); o[k + '_g'] = p['gamma']; o[k + '_rm2'] = p['rm2']; o[k + '_tau'] = float(np.nanmax(tau))
    o['shift'] = o['joint_g'][1] - o['wlsl_g'][1]; o['r_ratio'] = o['wlsl_rm2'][1] / o['joint_rm2'][1]; return o
if __name__ == '__main__':
    full = sys.argv[1]; tag, _, var = full.partition('_'); ns = int(sys.argv[2]) if len(sys.argv) > 2 else 2000; t0 = time.time(); 
    if var in ('slM', 'slD', 'slMD'):
        import sl_extra; MF.NOEXTRA = 'M' not in var[2:]; sl_extra.patch(MF, ('Abell 1201', 'Abell 963') if 'D' in var[2:] else ())
    Dt = MF.Data(['gnfw']); Dt.z = np.asarray(Dt.z); z0 = float(np.median(Dt.z)); inv = A.H.inventory().set_index('cluster')
    L = np.asarray(Dt.C('gnfw', int(A.SALP))); 
    if var in ('spec', 'ew'): sys.path.insert(0, str(A.ROOT / 'scripts/analysis/robustness')); sys.argv = ['x']; import audit_fits; audit_fits.patch_proj(var)
    if var in ('cspec', 'cew'): import projcell; R.arrays = projcell.arrays(var[1:])   # projection computed per grid cell
    if var in ('cal', 'rm5'):
        prof0 = A.prof
        def prof(d, acc, rmin=0.05, rmax=None):
            p = prof0(d, acc, rmin, min(rmax or 9, 0.5) if var == 'rm5' else rmax).copy()
            if var == 'cal': t = p.Tx ** 0.889; p['Txe'] = p.Txe * 0.889 * t / p.Tx; p['Tx'] = t
            return p
        A.prof = prof
        quad0 = R.quad
        def quad(d, G, sel):                                       # rm5: cube integrals end at the full outermost bin; re-reference to the new one, G'_i = G_i - (n_N'/n_i) G_N'
            n = len(d['r']); return quad0(d, G[..., :n] - G[..., n - 1:n] * d['v'] if G.shape[-1] > n else G, sel)
        R.quad = quad
    hs = R.arrays(Dt, inv, 'gnfw', dict(rmin=0.1) if var == 'r100' else {}); X = np.nonzero(hs['on'])[0]; assert len(X) == 17; fl = lambda c: np.array([bool(inv.loc[Dt.names[i]][c]) for i in X])
    if tag == 'all': S = {'A': X}
    elif tag in ('relaxed', 'unrelaxed'): S = {'A': X[fl('relaxed') == (tag == 'relaxed')]}
    elif tag in ('merger', 'nomerger'): S = {'A': X[fl('merger') == (tag == 'merger')]}
    elif tag in ('multi', 'single', 'relmulti', 'relsingle', 'unrmulti', 'unrsingle'):
        def nsl(i):
            try: return len(MF.datacov(MF.BYNAME[Dt.names[i]])[1])
            except Exception: return 0
        mu = np.array([nsl(i) > 0 for i in X]); s = mu if tag.endswith('multi') else ~mu; S = {'A': X[s & (fl('relaxed') == (tag[:3] == 'rel'))] if tag[:3] in ('rel', 'unr') else X[s]}
    elif tag.startswith('loo'): S = {'A': np.delete(X, int(tag[3:]))}
    else: p = np.random.default_rng(5500 + int(tag[4:])).permutation(X); S = {'A': np.sort(p[:7]), 'B': np.sort(p[7:])}
    out = {k: dict(fit(v, 1, ns), clusters=[Dt.names[i] for i in v]) for k, v in S.items()}; json.dump(out, open(A.OUTD / f'split_{full}.json', 'w'), indent=1)
    print(full, {k: (v['n'], np.round(v['wlsl_g'], 2).tolist(), np.round(v['joint_g'], 2).tolist(), round(v['shift'], 3), round(v['r_ratio'], 2)) for k, v in out.items()}, f'{time.time()-t0:.0f}s', flush=True)
