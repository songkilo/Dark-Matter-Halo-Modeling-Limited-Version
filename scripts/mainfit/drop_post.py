"""Per-cluster hierarchical posteriors (samples_<model>.npz) from a drop_<tag> refit, same format as post.py. python scripts/mainfit/drop_post.py <tag> <cluster> [...]"""
import sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import numpy as np, pandas as pd, mf, warnings; warnings.filterwarnings('ignore')
tag, drop = sys.argv[1], sys.argv[2:]; OD = mf.OUT / f'drop_{tag}'; CH = OD / 'chains'
t = pd.read_csv(mf.OUT / 'sample.csv'); sub = np.array([i for i, n in enumerate(t.cluster) if n not in drop]); z, cubes = mf.build_all(None, None, 'main'); z = np.asarray(z)
for m in ['nfw']:
    chains = [np.load(CH / f'{m}_{sd}.npz')['ch'].astype(float) for sd in range(2)]; flat = np.concatenate([c.reshape(-1, c.shape[-1]) for c in chains])
    h = mf.Hier(m, z[sub], cubes[m]['L'][sub], True); s, th = mf.cluster_posteriors(h, flat)
    np.savez_compressed(OD / f'hyper_{m}.npz', names=np.array(h.names), flat=flat[::max(1, len(flat) // 6000)].astype(np.float32), xm=h.xm)
    np.savez_compressed(OD / f'samples_{m}.npz', samples=s.astype(np.float32), hyper=th.astype(np.float32), hyper_names=np.array(h.names), clusters=t.cluster.values[sub], z=z[sub],
                        cols=np.array(['logM200', 'log10_c_m2' if m != 'beta' else 'log10_rc_Mpc', 'shape']))
