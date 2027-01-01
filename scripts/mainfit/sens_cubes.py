"""Sensitivity cubes for Tier A (baseline untouched). python scripts/mainfit/sens_cubes.py wlscale|boost  (NJ env processes)
wlscale: MF_WL_SCALE=10**0.21 (WL amplitude raised by the Sec. 5.7 offset); boost: MF_BOOST_RES=1 (residual member-dilution boost).
-> outputs/mainfit/cubes_sens_<tag>.npz (not committed)."""
import os, sys
tag = sys.argv[1]
if tag == 'wlscale': os.environ['MF_WL_SCALE'] = str(10 ** 0.21)
elif tag == 'boost': os.environ['MF_BOOST_RES'] = '1'
else: raise SystemExit('tag')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mf, pandas as pd, warnings; warnings.filterwarnings('ignore')
t = pd.read_csv(mf.OUT / 'sample.csv'); mf.build_all(t.cluster.tolist(), mf.SIGM, 'sens_' + tag, jobs=int(os.environ.get('NJ', 5)))
