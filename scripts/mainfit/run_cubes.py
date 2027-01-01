"""Build grid cubes: main (sigma_m 0.055) and widened-m (0.11). python scripts/mainfit/run_cubes.py"""
import sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import mf, warnings; warnings.filterwarnings('ignore')
t = mf.sample_table(); print(len(t), 'unflagged', t.unflagged.sum(), 'snr3', t.snr3.sum(), 'SL', t.sl.sum(), flush=True)
t.to_csv(mf.OUT / 'sample.csv', index=False)
mf.build_all(t.cluster.tolist(), mf.SIGM, 'main'); mf.build_all(t.cluster.tolist(), 2 * mf.SIGM, 'm2')
