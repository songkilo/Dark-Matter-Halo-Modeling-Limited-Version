"""Model grids of all probes (WL, theta_E, multi-radius SL, T(r)) for one cluster and one family.  python grids.py <iso|tot> <model,...> [n_jobs]
iso cnfw -> baseline caches (new files only); tot -> tot_lib caches"""
import sys, time, json, acc_lib as A, core_lib, lib, mf, bcg2, multi_pre as MP
from joblib import Parallel, delayed
def one(kind, n, m, acc):
    import tot_lib, res_pre, core_lib          # core_lib: registers cnfw in the worker
    if kind == 'tot' and not getattr(tot_lib, 'ON', False): tot_lib.use(); tot_lib.ON = True
    t = time.time(); K = {v['name']: v for v in json.load(open(lib.ROOT / 'outputs/analysis/wlsl_multi/kdata.json')).values()}
    if not (lib.CACHE / f'{mf.F(n)}__{m}.npz').exists(): lib.precompute(n, m)
    if not (lib.CACHE / f'{mf.F(n)}__{m}__b{lib.SLC}.npz').exists(): bcg2.pre(n, m)
    if n in K: import numpy as np; MP.pre(n, m, np.array(K[n]['R_kpc']) / 1000.)
    if n in A.MAP: res_pre.cube(n, acc, m, False)
    return f'{kind} {m} {n} {time.time() - t:.0f}s'
if __name__ == '__main__':
    kind, ms = sys.argv[1], sys.argv[2].split(','); assert kind == 'tot' or ms == ['cnfw']
    for r in Parallel(n_jobs=int(sys.argv[3]) if len(sys.argv) > 3 else 4, return_as='generator')(delayed(one)(kind, n, m, A.MAP.get(n)) for m in ms for n in lib.sl_clusters()): print(r, flush=True)
