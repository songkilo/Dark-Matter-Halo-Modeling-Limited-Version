"""Pointwise ELPD of the 5 existing models with the resolved ACCEPT likelihood (same code as wlsl_hse/res_fit.py), saved for dELPD vs SIDM. python x5models.py base|r100"""
import sys, pathlib; HERE = pathlib.Path(__file__).parent; sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parents[0] / 'wlsl_hse'))
import numpy as np, res_fit as R, mf, lib, multi_fit as MF, acc_lib as A
import sidm_fit as SF
v = sys.argv[1]; o = dict(rmin=0.1) if v == 'r100' else {}; cap = {}; orig = mf.loo_pointwise
def patched(h, flat, **kw):
    r = orig(h, flat, **kw); cap[h.model] = r[0]; return r
R.mf.loo_pointwise = patched; MF.FLOOR, MF.RHO = 0.10, 0.8
Dt = MF.Data(); inv = A.H.inventory().set_index('cluster'); R.run(Dt, inv, 'sx_' + v, o, lib.MODELS, nj=int(__import__('os').environ.get('NJ', 4)))
for m, e in cap.items(): np.save(SF.OUTD / 'cache' / f'el_X_{v}_{m}.npy', e)
