"""REAL-DATA run of the multi-model DM-vs-simulation offset Delta and gas/DM scale ratio q.
Per-cluster node posteriors are built from the main-fit grid cubes (outputs/mainfit/cubes_main.npz, WL only, flat interim prior in (logM, ln c), shape marginalised flat;
literature-mass prior N(lit, 0.3) kept in the posterior as in the mock validation; MR_LIT=0 -> flat). Estimators = scripts/analysis/hier.py / gasdm.py (unchanged).
Weights: outputs/mainfit/loo_weights.csv (stacking on pointwise PSIS-LOO elpd, main trend=1). python scripts/analysis/real_run.py"""
import os, sys, json
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(v, '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2] / 'scripts' / 'mocks_D'))
import numpy as np, pandas as pd
from scipy.special import logsumexp
import mockdm as MD, hier as H, gasdm as G, csim, multimodel as MM
sys.path.insert(0, str(MD.ROOT / 'scripts' / 'mainfit')); import mf, config, calib as C
OUT = MD.ROOT / 'outputs' / 'analysis'; MODELS = MM.MODELS; LN10 = np.log(10); SEL_MU, SEL_SD = float(np.log(1.11)), 0.05
SUBM = np.array([-0.25, 0.25]) * 0.1; SUBF = np.array([-0.375, -0.125, 0.125, 0.375]); STEP = {k: float(g[1] - g[0]) for k, g in mf.GY.items()}      # sub-cell nodes in units of the grid step (log c 0.065, log r_c 0.09)


def c_edge(yk, lnc, y):
    """lower edge of the ln c grid at the M and shape of each node (y = log10 c or log10 r_c of the node) and its width"""
    g = mf.GY[yk]; HC = STEP[yk] / 2; return (np.full(np.shape(lnc), (g[0] - HC) * LN10) if yk == 'c' else lnc + (y - g[-1] - HC) * LN10), (g[-1] - g[0] + 2 * HC) * LN10
MP = os.environ.get('MR_MPRIOR', 'lit'); TAG = {'lit': '', 'flat': '_nolit', 'pop': '_pop'}[MP] + ('_drop' + os.environ['MR_DROPTAG'] if os.environ.get('MR_DROP') else '') + ('_awl' + os.environ['MR_DROPTAG'] + '_' + os.environ['MR_AWL'] if os.environ.get('MR_AWL') else '') + ('_cubes' + os.environ['MR_CUBES'] if os.environ.get('MR_CUBES', 'main') != 'main' else '')      # mass prior: lit = N(lit,0.3) (mock-validated); flat; pop = N(muM,sM) of the main-fit hyper posterior of that model (empirical Bayes)


def lit_masses(names): lm = C.lit_masses(); return np.array([lm[config._norm(n)] for n in names])


def r200(M, z): return (3 * 10 ** np.asarray(M) / (4 * np.pi * 200 * np.vectorize(mf.P.rho_crit)(z))) ** (1 / 3)      # Mpc


def build_ps(L, model, z, lit, mp='flat'):
    """L [N,nM,ny,ns] -> dict(M,lnc,w (N,n), logZ(N))."""
    N = len(z); Ms, Cs, Ws, LZ, Lo = [], [], [], [], []; yk = mf.YKIND[model]; gy = mf.GY[yk]; gs = mf.GS.get(model, np.array([np.nan])); ns = len(gs); SUBC = SUBF * STEP[yk]
    for i in range(N):
        ll = L[i].copy(); ll = np.where(np.isfinite(ll), ll, -1e30)
        if mp == 'lit': ll = ll - 0.5 * ((mf.GM[:, None, None] - lit[i]) / 0.3) ** 2
        ll = ll - np.log(ns); LZ.append(logsumexp(ll) - np.log(len(mf.GM) * len(gy)))
        if yk == 'c':
            m = ll.max(2); lm = m + np.log(np.exp(ll - m[..., None]).sum(2)); w = np.exp(lm - lm.max()); w /= w.sum()          # [nM,ny]
            Mx = mf.GM[:, None, None, None] + SUBM[None, None, :, None] + 0 * SUBC[None, None, None, :] + 0 * gy[None, :, None, None]; Cx = (gy[None, :, None, None] + SUBC[None, None, None, :] + 0 * SUBM[None, None, :, None]) * LN10
            Wx = np.broadcast_to(w[:, :, None, None], Mx.shape) / (len(SUBM) * len(SUBC)); Cx = np.broadcast_to(Cx, Mx.shape); yx = None
        else:   # beta: ln c_-2 = ln r200 - ln rc - 0.5 ln(2/(3 beta-2)); nodes over (M, y, beta)
            w = np.exp(ll - ll.max()); w /= w.sum()                                                                              # [nM,ny,nb]
            Mx = mf.GM[:, None, None, None, None] + SUBM[None, None, None, :, None] + 0 * SUBC[None, None, None, None, :] + 0 * gs[None, None, :, None, None] + 0 * gy[None, :, None, None, None]
            yx = gy[None, :, None, None, None] + SUBC[None, None, None, None, :] + 0 * SUBM[None, None, None, :, None] + 0 * gs[None, None, :, None, None]
            bx = gs[None, None, :, None, None] + 0 * Mx
            Cx = np.log(r200(Mx, z[i])) - yx * LN10 - 0.5 * np.log(2 / (3 * bx - 2)); Wx = np.broadcast_to(w[:, :, :, None, None], Mx.shape) / (len(SUBM) * len(SUBC))
        lo, W = c_edge(yk, Cx, yx); Lo.append(np.ravel(lo)); Ms.append(np.ravel(Mx)); Cs.append(np.ravel(Cx)); Ws.append(np.ravel(Wx))
    return dict(M=np.array(Ms), lnc=np.array(Cs), w=np.array(Ws), logZ=np.array(LZ), lo=np.array(Lo), W=np.full(N, W))


def published_single(b):
    """Verified published rows as SINGLE beta-model fits (the definition of the gas core radius in q). The r_c of a modified beta model (Vikhlinin+06: cusp, outer steepening)
    or of the inner part of a double beta model is another quantity: such rows give their published single fit (rc_single_*) if there is one, else no row (own Chandra fit is used)."""
    out = b[b.status == 'verified'].copy()
    for i, r in out.iterrows():
        if 'NOT a pure' in str(r.model) or 'inner comp' in str(r.model):
            if not np.isfinite(r.rc_single_kpc_planck18): out = out.drop(i); continue
            out.loc[i, ['rc_kpc_planck18', 'rc_kpc_orig', 'rc_err_kpc_orig', 'beta', 'n_e0_cm3', 'n_e0_err']] = [r.rc_single_kpc_planck18, r.rc_single_kpc_planck18, r.rc_single_relerr * r.rc_single_kpc_planck18, r.beta_single, np.nan, np.nan]
    return out


def gas_table(sample):
    """gas rc posterior (Gaussian in ln rc): published verified beta-fits (rc_planck18) preferred, else own Chandra fit passing sanity cuts."""
    g = pd.read_csv(MD.ROOT / 'outputs/xray/gas_fits.csv'); b = pd.read_csv(MD.ROOT / 'data/gas_beta_params.csv'); rows = {}
    g['k'] = g['name'].map(config._norm); b['k'] = b['name'].map(config._norm)
    for r in g[(g.core_excised == 0) & (g.rc_kpc > 0) & (g.net_counts > 1000) & (g.beta < 1.6) & (g.beta > 0.4) & (g.rc_kpc < 1500)].itertuples():
        if 'prior_edge' in str(r.flags) or r.k in rows: continue
        rows[r.k] = (np.log(r.rc_kpc), max(0.15, r.rc_kpc_err / r.rc_kpc), 'chandra')
    for r in published_single(b).itertuples():
        e = r.rc_err_kpc_orig / r.rc_kpc_orig if np.isfinite(r.rc_err_kpc_orig) and r.rc_kpc_orig > 0 else 0.2
        rows[r.k] = (np.log(r.rc_kpc_planck18), max(0.15, e), 'published')
    return {n: rows[config._norm(n)] for n in sample if config._norm(n) in rows}


def gas_nodes(tab, names):
    GN = np.linspace(-3, 3, 25); lrc, w = [], []
    for n in names:
        m, s, _ = tab[n]; lrc.append(m + s * GN); ww = np.exp(-0.5 * GN ** 2); w.append(ww / ww.sum())
    return dict(lrc=lrc, lrm2=lrc, w=w)


def sub(ps, idx): return {k: v[idx] for k, v in ps.items()}


def main():
    d = np.load(mf.OUT / f"cubes_{os.environ.get('MR_CUBES', 'main')}.npz", allow_pickle=True); cu = d['cubes'].item(); z = np.asarray(d['z']); names = [str(n) for n in d['names']]
    # MR_CUBES=m2: sigma_m x2 cubes
    DROP = [x for x in os.environ.get('MR_DROP', '').split(',') if x]                       # drop clusters (weights from outputs/mainfit/drop_<MR_DROPTAG>/loo_weights.csv)
    if DROP:
        keep = np.array([n not in DROP for n in names]); assert (~keep).sum() == len(DROP); z = z[keep]; names = [n for n, k in zip(names, keep) if k]
        cu = {m: dict(L=cu[m]['L'][keep]) for m in MODELS}
    if os.environ.get('MR_AWL'):                                                              # global WL amplitude grid slice (scripts/mainfit/awl.py): cubes_awl.npz L [N, nA, ...]
        cu = {m: dict(L=cu[m]['L'][:, int(os.environ['MR_AWL'])]) for m in MODELS}
    N = len(z)
    lit = lit_masses(names); mw = {k: MM.mainfit_weights(k) for k in ('weight', 'weight_pbma')}; rng = np.random.default_rng(2026)
    if DROP or os.environ.get('MR_AWL'):
        wd = pd.read_csv(mf.OUT / f"drop_{os.environ['MR_DROPTAG']}" / 'loo_weights.csv'); mw['weight'] = dict(zip(wd.model, wd.weight / wd.weight.sum())); mw['weight_pbma'] = {m: 0.2 for m in MODELS}
    import mprior as MPR; POP = {}; PS = {}
    for m in MODELS:
        PS[m] = build_ps(cu[m]['L'], m, z, lit, 'lit' if MP == 'lit' else 'flat')
        if MP == 'pop': POP[m] = MPR.eb_fit(PS[m]); PS[m] = MPR.reweight(PS[m], *POP[m])
    print('EB pop prior (mu,s):', {k: tuple(round(x, 3) for x in v) for k, v in POP.items()}, flush=True)
    lz = np.array([PS[m]['logZ'] for m in MODELS]); W = {'stack_LOO': np.array([mw['weight'][m] for m in MODELS]),
          'pbma_LOO': np.array([mw['weight_pbma'][m] for m in MODELS]), 'equal': np.full(5, 0.2), 'evidence_stack': MM.stack(lz)}
    best = MODELS[int(np.argmax(W['stack_LOO']))]; rows = []; hyp = {}; sigs = {}
    for ref in ('diemer19', 'ludlow16'):
        pdf = {}
        for m in MODELS:
            h = H.resid_hist(PS[m], z, ref); f = H.fit_groups(h, np.zeros(N, int)); pdf[m] = f['pg'][0]; x = f['mus']; hyp[(ref, m)] = H.dm_joint(h); sg = H.sig_summ(f['psig'])
            sigs[(ref, m)] = sg
        var = dict(pdf)
        for k, w in W.items(): var['avg_' + k] = sum(wi * pdf[m] for wi, m in zip(w, MODELS))
        var['best_' + best] = pdf[best]
        for v, p in var.items():
            for sel in (0, 1):
                pp = H.conv_prior(p, x, [SEL_MU], [SEL_SD]) if sel else p; s = H.summ(pp, x)
                rows.append(dict(ref=ref, variant=v, sel_prior=sel, mean=s['mean'], sd=s['sd'], lo68=s['lo68'], hi68=s['hi68'], lo95=s['lo95'], hi95=s['hi95'], sig_int=sigs.get((ref, v), np.nan)))
    dm = pd.DataFrame(rows); dm.to_csv(OUT / f'real_delta{TAG}.csv', index=False)
    # no lit-prior sensitivity for the LOO-stacked average
    # gas / DM
    tab = gas_table(names); gnames = [n for n in names if n in tab]; gi = np.array([names.index(n) for n in gnames]); gs = gas_nodes(tab, gnames); print('gas clusters', len(gnames), pd.Series([tab[n][2] for n in gnames]).value_counts().to_dict(), flush=True)
    ref = 'diemer19'; qp = {}; qsig = {}; slope = {}; xq = np.arange(-3, 3.001, 0.01); xz = np.log((1 + z[gi]) / 1.3)
    for m in MODELS:
        ds, sg = H.draw_hyper(*hyp[(ref, m)], H.NDRAW, rng); pm = 0; psq = 0
        for d_, s_ in zip(ds, sg): fg_ = H.fit_groups(G.pair_hist_pop(gs, sub(PS[m], gi), z[gi], 'rc', d_, s_, ref), np.zeros(len(gi), int), -3, 3); pm = pm + fg_['pg'][0]; psq = psq + fg_['psig']
        qsig[m] = H.sig_summ(psq / psq.sum())            # posterior mean of the intrinsic scatter sigma_ln q
        qp[m] = pm / pm.sum()
        hh = G.pair_hist_pop(gs, sub(PS[m], gi), z[gi], 'rc', *[float(np.sum(ds) / len(ds)), float(np.mean(sg))], ref); bg, pb = H.fit_slope(hh, xz, mus=np.arange(-2, 1.001, 0.02)); slope[m] = pb
    qv = dict(qp)
    for k, w in W.items(): qv['avg_' + k] = sum(wi * qp[m] for wi, m in zip(w, MODELS))
    sl = dict(slope)
    for k, w in W.items(): sl['avg_' + k] = sum(wi * slope[m] for wi, m in zip(w, MODELS))
    qs = dict(qsig)
    for k, w in W.items(): qs['avg_' + k] = sum(wi * qsig[m] for wi, m in zip(w, MODELS))
    qr = []
    for v, p in qv.items():
        s = H.summ(p, xq); qr.append(dict(variant=v, mu_q=s['mean'], sd=s['sd'], q=float(np.exp(s['med'])), q_lo68=float(np.exp(s['lo68'])), q_hi68=float(np.exp(s['hi68'])), b_mean=float((sl[v] * bg).sum()), b_sd=float(np.sqrt((sl[v] * (bg - (sl[v] * bg).sum()) ** 2).sum())), n=len(gi), sig_ln_q=qs.get(v, np.nan)))
    pd.DataFrame(qr).to_csv(OUT / f'real_q{TAG}.csv', index=False); pd.DataFrame(dict(model=MODELS, **{k: v for k, v in W.items()})).to_csv(OUT / f'real_weights{TAG}.csv', index=False)
    np.savez_compressed(OUT / f'real_pdfs{TAG}.npz', x=x, xq=xq, bg=bg, **{f'q_{m}': qp[m] for m in MODELS}); print(dm[dm.sel_prior == 0].round(3).to_string()); print(pd.DataFrame(qr).round(3).to_string())


if __name__ == '__main__': main()
