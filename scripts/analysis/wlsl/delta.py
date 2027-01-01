"""Delta (DM vs diemer19), base and DMO-equivalent, on the 20 SL clusters: WL vs WL+SL(naive/sys). Reuses real_run.build_ps / checks.dmo_convention (read-only).
python delta.py  (needs real_loo.csv for stacking weights; MR_MPRIOR=pop default)"""
import os, sys; os.environ.setdefault('MR_MPRIOR', 'pop'); sys.argv = sys.argv[:1]
HERE = __import__('pathlib').Path(__file__).parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent / 'checks'))
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lib, dmo_convention as DC
R, H, mf, MPRI = DC.R, DC.H, DC.mf, DC.MPRI
names = lib.sl_clusters(); N = len(names); z = np.array([float(lib.load(n, 'nfw')['z']) for n in names]); lit = R.lit_masses(names)
Dm = {m: [lib.load(n, m) for n in names] for m in lib.MODELS}
Lwl = {m: np.array([lib.wl_loglike(Dm[m][i], Dm[m][i]['g']) for i in range(N)]) for m in lib.MODELS}
C = {'WL': Lwl, 'WL+SL naive': {m: Lwl[m] + np.array([lib.sl_loglike(Dm[m][i], *Dm[m][i]['thE'][:2], False) for i in range(N)]) for m in lib.MODELS},
     'WL+SL sys': {m: Lwl[m] + np.array([lib.sl_loglike(Dm[m][i], *Dm[m][i]['thE'][:2], True) for i in range(N)]) for m in lib.MODELS}}
loo = pd.read_csv(lib.OUT / 'real_loo.csv'); rows = []
for cond, Lc in C.items():
    W = loo[(loo.cond == cond) & (loo.trend == 0)].set_index('model').stack_w.reindex(lib.MODELS).values; pdfs = {}
    for m in lib.MODELS:
        ps = DC.pad(DC.build_ps_shape(Lc[m], m, z, lit, 'flat')); mu, s = MPRI.eb_fit(ps); ps = dict(MPRI.reweight(ps, mu, s), sh=ps['sh'])
        p2 = DC.dmo(ps, m, z)
        for tag, p in (('base', ps), ('dmo', p2)):
            h = H.resid_hist(p, z, 'diemer19'); f = H.fit_groups(h, np.zeros(N, int)); pdfs[(tag, m)] = f['pg'][0]; x = f['mus']
    for tag in ('base', 'dmo'):
        pdfs[(tag, 'stack')] = sum(w * pdfs[(tag, m)] for w, m in zip(W, lib.MODELS))
        for m in lib.MODELS + ['stack']:
            for sel in (0, 1):
                p = pdfs[(tag, m)]; p = H.conv_prior(p, x, [R.SEL_MU], [R.SEL_SD]) if sel else p; s = H.summ(p, x)
                rows.append(dict(cond=cond, conv=tag, model=m, sel=sel, mean=s['mean'], sd=s['sd'], lo95=s['lo95'], hi95=s['hi95']))
    print(cond, 'done', flush=True)
r = pd.DataFrame(rows); r.to_csv(lib.OUT / 'delta_sl20.csv', index=False); print(r[(r.model == 'stack')].round(3).to_string())
