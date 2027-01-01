"""Longer re-run (20000 steps) of ensembles whose R-hat was >1.01 at 8000 steps (sl|beta, unflagged|beta)."""
import sys, time, warnings; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent)); warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, mf
from joblib import Parallel, delayed
t = pd.read_csv(mf.OUT / 'sample.csv'); allix = np.arange(len(t)); CH = mf.OUT / 'chains'
cfg = {'sl': (allix, True), 'unflagged': (allix[t.unflagged.values], False)}
def go(v, sd):
    sub, sl = cfg[v]; z, cubes = mf.build_all(None, None, 'main'); L = cubes['beta']['L'].copy()
    if sl: L = L + np.where(cubes['beta']['hasSL'][:, None, None, None], cubes['beta']['TE'], 0.0)
    h = mf.Hier('beta', z[sub], L[sub], True); ch, lp, tau = mf.run_emcee(h, 1000 + sd + 17 * 3, nsteps=20000, burn=5000)
    np.savez_compressed(CH / f'{v}_beta_1_{sd}.npz', ch=ch.astype(np.float32), tau=tau, secs=0.0)
Parallel(n_jobs=8)(delayed(go)(v, sd) for v in cfg for sd in range(4))
