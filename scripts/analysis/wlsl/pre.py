"""Precompute grid caches for the 20 SL clusters x 5 models. python scripts/analysis/wlsl/pre.py [jobs=3]"""
import sys, warnings; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent)); warnings.filterwarnings('ignore')
import lib, time
from joblib import Parallel, delayed
lib.CACHE.mkdir(parents=True, exist_ok=True)
jobs = [(n, m) for n in lib.sl_clusters() for m in lib.MODELS if not (lib.CACHE / f'{lib.mf.F(n)}__{m}.npz').exists()]
print(len(jobs), 'jobs', flush=True); t0 = time.time()
for r in Parallel(n_jobs=int(sys.argv[1]) if len(sys.argv) > 1 else 3, return_as='generator')(delayed(lib.precompute)(n, m) for n, m in jobs): print(r, f'{time.time()-t0:.0f}s', flush=True)
