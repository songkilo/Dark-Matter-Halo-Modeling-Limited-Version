"""SIDM limit with the extra SL variants of wlsl_multi/sl_extra.py (20 clusters, settings of audit_fits.sidm_task).
python slx_sidm.py cube             A2390 multi-radius grid of the sidm family
python slx_sidm.py <base|M|D|MD>    -> outputs/analysis/robustness/slx_<variant>_sidm.json"""
import sys, json, numpy as np, acc_lib as A, multi_fit as MF, sl_extra
sys.path.insert(0, str(A.ROOT / 'scripts/analysis/robustness')); sys.path.insert(0, str(A.ROOT / 'scripts/analysis/sidm'))
if __name__ == '__main__':
    v = sys.argv[1]
    if v == 'cube':
        import sidm_pre as SP, multi_pre as MP
        MP.CAC = sl_extra.X; r = next(iter(json.load(open(sl_extra.X / 'kdata_extra.json')).values())); SP.register(r['name']); MP.pre(r['name'], 'sidm', np.array(r['R_kpc']) / 1000.)
    else:
        import audit_fits as AF, sidm_fit as SF
        if v != 'base': MF.NOEXTRA = 'M' not in v; sl_extra.patch(MF, ('Abell 1201', 'Abell 963') if 'D' in v else ())
        if 'M' in v:                                    # SData reads the sidm grids from the main cache only: add A2390 here
            i0 = SF.SData.__init__; T = np.load(sl_extra.X / 'A2390__sidm__m.npz')['TH']
            def init(self, nm='sidm'): i0(self, nm); self.TM[nm]['A2390'] = T
            SF.SData.__init__ = init
        D = SF.SData('sidm'); assert ('A2390' in D.TM['sidm']) == ('M' in v); print(v, 'multi-radius clusters', len(D.multi), 'A2390' in [D.names[i] for i in D.multi], flush=True); AF.sidm_task('slx_' + v)
