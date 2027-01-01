"""DM-only c-M relation (colossus) on the project cosmology; cached 2D table in (log10 M200c [Msun], z).
Definitions: M200c = mass inside r200c (mean density 200 rho_crit(z)), c = r200c/r_s (NFW) = r200c/r_-2 (Einasto-like).
Models: diemer19 (NFW r_s fits, median, primary NFW reference), ludlow16 (defined via r_-2; primary Einasto reference).
Cosmology = config.COSMO (Planck18 H0, Om0, Ob0) + ns=0.9665, sigma8=0.8102 (Planck18 TT,TE,EE+lowE+lensing+BAO); colossus
'planck18' preset has Om0=0.3111 (vs 0.30966) so a custom flat LCDM is registered instead. M in Msun (colossus uses Msun/h; converted)."""
import sys, warnings
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import config
from scipy.interpolate import RegularGridInterpolator
from colossus.cosmology import cosmology
from colossus.halo import concentration as CC
CO = config.COSMO; h = CO.h
_cos = cosmology.setCosmology('DM_planck18', dict(flat=True, H0=CO.H0.value, Om0=CO.Om0, Ob0=CO.Ob0, sigma8=0.8102, ns=0.9665, Tcmb0=CO.Tcmb0.value))
LM = np.arange(13.6, 16.01, 0.1); ZZ = np.arange(0.0, 1.81, 0.1); _T = {}
SIM = {'nfw': 'diemer19', 'einasto': 'ludlow16'}; ALT = {'nfw': 'ludlow16', 'einasto': 'diemer19'}


def table(model):
    if model not in _T:
        f = ROOT / 'outputs' / 'analysis' / f'csim_{model}.npy'
        if f.exists(): t = np.load(f)
        else:
            warnings.filterwarnings('ignore'); t = np.array([[CC.concentration(10 ** m * h, '200c', z, model=model) for z in ZZ] for m in LM]); np.save(f, t)
        _T[model] = RegularGridInterpolator((LM, ZZ), np.log(t), bounds_error=False, fill_value=None)
    return _T[model]


def ln_csim(logM, z, model='diemer19', dm_to_tot=0.0):
    """ln c_sim(M200c,z). dm_to_tot: log10 shift applied to M before lookup (e.g. -log10(1-f_b)=0.074 for DM->total mass)."""
    logM, z = np.broadcast_arrays(np.asarray(logM, float) + dm_to_tot, np.asarray(z, float))
    return table(model)(np.stack([logM, z], -1))

if __name__ == '__main__':
    import colossus; print('colossus', getattr(colossus, '__version__', 'n/a'), 'h', h)
    for m in ('diemer19', 'ludlow16'): print(m, np.exp(ln_csim([14.7, 15.0, 15.3], 0.3, m)).round(2), 'ratio L/D @15,z=.3 ->', 0)
