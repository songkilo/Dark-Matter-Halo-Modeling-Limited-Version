"""Second worker for bcg.py pre: processes the job list in reverse order, skipping existing caches."""
import sys; sys.argv = ['bcg.py', 'none']; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import bcg, lib, mf
for n, m in [(n, m) for n in lib.sl_clusters() for m in lib.MODELS][::-1]:
    if not (lib.CACHE / f'{mf.F(n)}__{m}__f.npz').exists(): print(bcg.pre(n, m), flush=True)
