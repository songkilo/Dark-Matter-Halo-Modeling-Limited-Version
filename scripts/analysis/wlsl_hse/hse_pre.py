"""Cache ln M_tot(<r_j) model grids per (cluster, model). python hse_pre.py"""
import numpy as np, hse_lib as H, mf, lib
from joblib import Parallel, delayed
def one(name, row, model):
    f = H.CAC / f'{mf.F(name)}__{model}__hse.npz'
    if f.exists(): return
    mb = H.baryons(name, row); z = mf.load_cluster(name).z
    np.savez_compressed(f, lnM=H.model_grid(name, model, z, mb).astype(np.float32), mbar=mb)
if __name__ == '__main__':
    inv = H.inventory(); inv = inv[inv.sl & inv.has_x]
    Parallel(n_jobs=18)(delayed(one)(r.cluster, r, m) for _, r in inv.iterrows() for m in lib.MODELS); print('done', len(inv))
