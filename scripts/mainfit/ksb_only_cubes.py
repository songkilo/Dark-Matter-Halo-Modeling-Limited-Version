"""Variant of cubes_awl.npz in which the WL amplitude A_WL acts on the KSB+ clusters only: the 10 public-catalogue clusters (HSC Y3, KiDS-1000) get their A=1 slice at every grid node.
python scripts/mainfit/ksb_only_cubes.py -> outputs/mainfit/cubes_awlk.npz"""
import sys, re, pathlib, numpy as np
R = pathlib.Path(__file__).resolve().parents[2]; sys.path.insert(0, str(R)); import config
d = np.load(R / 'outputs/mainfit/cubes_awl.npz', allow_pickle=True); names = [str(n) for n in d['names']]; xg = list(d['xg']); i0 = xg.index(0.0)
rows = [[x.strip() for x in l.split('&')] for l in (R / 'documents/paper/v1/tab_percluster.tex').read_text().splitlines() if '&' in l]      # per-cluster table: name, z, WL route
zt = np.array([float(r[1]) for r in rows]); rt = [r[2] for r in rows]; z = np.asarray(d['z'], float)
from scipy.optimize import linear_sum_assignment as lsa
ii, jj = lsa(np.abs(z[:, None] - zt[None])); assert np.abs(z[ii] - zt[jj]).max() < 6e-4; pub = np.zeros(len(z), bool); pub[ii] = [rt[j] in ('HSC Y3', 'KiDS-1000') for j in jj]
print('public', pub.sum(), 'KSB+', (~pub).sum(), [(names[i], rows[j][0]) for i, j in zip(ii, jj) if pub[i]])
cu = d['cubes'].item()
for m in cu:
    L = cu[m]['L']; L[pub] = L[pub][:, [i0]]; cu[m]['L'] = L
np.savez_compressed(R / 'outputs/mainfit/cubes_awlk.npz', z=d['z'], cubes=np.array(cu, dtype=object), names=d['names'], xg=d['xg'])
