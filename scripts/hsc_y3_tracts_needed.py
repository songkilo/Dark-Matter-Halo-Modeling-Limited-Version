"""Print comma-separated tract ids overlapping covered clusters of FIELD (from the _pz files). usage: FIELD"""
import sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hsc_y3_cutouts as C, shear_cat as SC
field = sys.argv[1]
cov = pd.read_csv(C.H / 'coverage_hsc_y3.csv'); cl = cov[(cov.field == field) & (cov.ann_cov > 0.05)].merge(pd.read_csv(C.ROOT / 'data/shear_coverage.csv')[['name', 'ra', 'dec']], on='name')
pz = C.load_pz(field); T = set()
for _, c in cl.iterrows():
    Dl = SC.d_ang(c.z); rad = min(1.0, np.degrees(4.0 / Dl)); x, y = SC.tangent_offsets(pz.pz_ra.values, pz.pz_dec.values, c.ra, c.dec)
    T |= set(pz.tract[np.hypot(x, y) < np.radians(rad)].astype(int))
print(','.join(map(str, sorted(T))))
