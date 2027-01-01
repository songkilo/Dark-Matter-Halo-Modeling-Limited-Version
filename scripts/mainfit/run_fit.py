"""Run all hierarchical ensembles (resumable). python scripts/mainfit/run_fit.py [--jobs 19] [--quick]
Variants: main (all 52, trend + notrend), unflagged, snr3, sl (use_sl), m2 (sigma_m x2 cubes)."""
import os, sys, argparse, time, warnings; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import numpy as np, pandas as pd, mf
warnings.filterwarnings('ignore')
CH = mf.OUT / 'chains'; CH.mkdir(exist_ok=True)
ap = argparse.ArgumentParser(); ap.add_argument('--jobs', type=int, default=19); ap.add_argument('--quick', action='store_true'); a = ap.parse_args()
t = pd.read_csv(mf.OUT / 'sample.csv'); allix = np.arange(len(t))
V = {'main': (allix, False, 'main', 4), 'unflagged': (allix[t.unflagged.values], False, 'main', 4), 'snr3': (allix[t.snr3.values], False, 'main', 4),
     'sl': (allix, True, 'main', 4), 'm2': (allix, False, 'm2', 4)}
jobs = []
for v, (sub, sl, ct, ns) in V.items():
    for m in mf.MODELS:
        for tr in ([True, False] if v == 'main' else [True]):
            for sd in range(ns if tr or v != 'main' else 4):
                f = CH / f'{v}_{m}_{int(tr)}_{sd}.npz'
                if not f.exists(): jobs.append((f, (v, m, tr, 1000 + sd + 17 * mf.MODELS.index(m), sub, sl, ct)))
print(len(jobs), 'jobs', flush=True)

def run(f, args):
    v, m, tr, seed, sub, sl, ct = args; t0 = time.time()
    _, ch, tau = mf.fit_job((v, m, tr, seed, sub, sl, ct))
    t_ = f.with_name('part_' + f.name); np.savez_compressed(t_, ch=ch.astype(np.float32), tau=tau, secs=time.time() - t0); os.replace(t_, f); return str(f.name), time.time() - t0

if a.quick: jobs = jobs[:2]
from joblib import Parallel, delayed
t0 = time.time()
for r in Parallel(n_jobs=a.jobs, return_as='generator')(delayed(run)(f, x) for f, x in jobs): print(r, f'{time.time() - t0:.0f}s', flush=True)
