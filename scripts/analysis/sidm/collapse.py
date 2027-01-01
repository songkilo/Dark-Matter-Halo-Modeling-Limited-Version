"""Gravothermal collapse timescale estimate (Balberg+02; Koda & Shapiro 2011; Essig+19): t_c = 150/C / [(sigma/m) rho_s r_s sqrt(4 pi G rho_s)], C=0.75, velocity-independent sigma. python collapse.py"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).parent)); sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / 'wlsl'))
import numpy as np, sidm_lib as S, lib, mf
from lib import P
MPC_KMS_GYR = 977.8; C = 0.75
names = lib.sl_clusters(); out = []; lines = ['sigma/m | t_c [Gyr] median [min,max] over 20 clusters (M200=10^14.98, c=10^0.672 at each z) | t_age/t_c at 5 / 10 Gyr (median)']
for sm in (0.072, 0.1, 0.3, 1.0, 2.0):
    tc = []
    for n in names:
        cl = mf.load_cluster(n); rho_s, r_s = P.from_M200_c(P.NFW, 14.98, 10 ** 0.672, None, cl.z)
        tc.append(150 / C / (sm * S.CM2G * rho_s * r_s * np.sqrt(4 * np.pi * S.G * rho_s)) * MPC_KMS_GYR)
    tc = np.array(tc); lines.append(f'{sm:5.3f} | {np.median(tc):8.0f} [{tc.min():.0f},{tc.max():.0f}] | {5/np.median(tc):.3f} / {10/np.median(tc):.3f}')
print('\n'.join(lines)); open(pathlib.Path(__file__).parents[3] / 'outputs/analysis/sidm/collapse.txt', 'w').write('\n'.join(lines))
