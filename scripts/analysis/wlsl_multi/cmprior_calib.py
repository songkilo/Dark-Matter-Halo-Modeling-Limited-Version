"""Forward NFW-null (SL-free pool) mock calibration with the D19 c-M-z prior in the fit (same mocks as calib_multi.py).
python cmprior_calib.py <truth> <rep0> <rep1> <nsteps> <sigdex>   -> gcm_<truth>_b0_free_cm<sig>_<r0>_<r1>.csv"""
import sys, os, pathlib, runpy; HERE = pathlib.Path(__file__).parent; sys.path.insert(0, str(HERE))
import cmprior as CM, mf
truth, r0, r1, ns, sg = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], float(sys.argv[5]); orig = mf.Hier
mf.Hier = lambda m, z, L, trend=False: CM.HCM(m, z, L, sg)      # HCM already subclasses the original Hier
os.environ['SL_TAG'] = f'_cm{int(round(sg*100))}'
sys.argv = ['calib_multi.py', truth, '0', r0, r1, ns, 'free']; runpy.run_path(str(HERE / 'calib_multi.py'), run_name='__main__')
