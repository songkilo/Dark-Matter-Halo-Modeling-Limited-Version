"""After `env_queue.py grid`: cells that a table builder skipped after an error (bcg2.pre and multi_pre.pre leave zeros and go on, e.g. after a MemoryError).
Convergence at the lens radii: a computed cell is never zero in all nodes.  Einstein radius: zero is allowed (no ring), but not above a mass with a ring, because it grows with mass (not covered: a skipped cell at the lowest mass).  T(r) cube: no undefined values.
python env_tables.py [families]   -> one line per family and list of bad tables; exit code 1 if there is one"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np, sidm_env as V, lib, mf, multi_pre as MP
bad = []
for fam in sys.argv[1:] or [f for f in V.FAM if f != 'nfw']:
    n = miss = 0
    for k in range(len(V.FAM[fam])):
        for c in lib.sl_clusters():
            nm = f'{mf.F(c)}__{V.name_of(fam, k)}'
            if not V.is_done(V.CAC / f'{nm}.ok'): miss += 1; continue
            n += 1; z = np.load(lib.CACHE / f'{nm}__b{lib.SLC}.npz')['TH'].reshape(len(V.GM), -1, len(V.GSS), 50); zero = (z == 0).all(-1); b = int((zero[1:] & np.logical_or.accumulate(~zero, 0)[:-1]).sum()); f = MP.CAC / f'{nm}__m.npz'
            if f.exists(): m = np.load(f)['TH']; b += int((m == 0).reshape(m.shape[:3] + (-1,)).all(-1).sum())
            g = V.A.CAC / f'{nm}__res.npz'
            if g.exists(): b += int((~np.isfinite(np.load(g)['G'])).any(-1).sum())
            if b: bad.append((nm, b))
    print(fam, 'tables', n, 'missing', miss, flush=True)
print('tables with skipped cells:', len(bad), bad[:12]); sys.exit(1 if bad else 0)
