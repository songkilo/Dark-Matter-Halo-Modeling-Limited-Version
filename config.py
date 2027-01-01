import ast, re
from pathlib import Path
import numpy as np
import pandas as pd
from astropy.cosmology import Planck18
import astropy.units as u

PROJECT = Path(__file__).resolve().parent
DATA_DIR = PROJECT / 'data'
MAP_DIR = DATA_DIR / 'DM_maps'
OUT_DIR = PROJECT / 'outputs'
OUT_DIR.mkdir(exist_ok=True)
import os
# Large external data (never in git): folder next to the repo by default; override with env var DM_EXT.
ARCHIVE = Path(os.environ.get('DM_ARCHIVE', PROJECT.parent / 'Dark Matter Archive'))      # folder outside the repository, not an input of the analysis
DM_EXT = Path(os.environ.get('DM_EXT', PROJECT.parent / 'DM_external'))
# X-ray pipeline paths (override with env vars)
CHANDRA_RAW = Path(os.environ.get('CHANDRA_RAW', DM_EXT / 'chandra'))
CHANDRA_RED = Path(os.environ.get('CHANDRA_RED', DM_EXT / 'chandra_red_cloud'))
XRAY_OUT = OUT_DIR / 'xray'
COSMO = Planck18
FWHM_ARCSEC = 60.0

FOV24 = {'Abell 1201', 'Abell 1689', 'Abell 383', 'Abell 963', 'Cl0024',
         'Coma Cluster', 'MACSJ 1206'}
ALREADY_MPC2 = {'ACT_CL_J0215.4_0030', 'CAMIRA_J1610.3_4325', 'HSCJ015718_024935',
                'HSCJ015801_024426', 'HSCJ020019_061754', 'HSCJ020517_043920',
                'HSCJ020654_022328', 'SpARCS_J0224_0034', 'XLSS_J022303.0_043622'}


def _norm(s):
    s = s.lower()
    if s.startswith('result_'):
        s = s[7:]
    return re.sub(r'[^a-z0-9]', '', s)


def load_redshifts():
    txt = (DATA_DIR / 'Cluster_Redshift.md').read_text(encoding='utf-8')
    return ast.literal_eval(txt[txt.index('{'):txt.rindex('}') + 1])


def _match(stem_norm, zd):
    keys = {k: _norm(k) for k in zd}
    ex = [k for k, n in keys.items() if n == stem_norm]
    if len(ex) == 1:
        return ex[0]
    assert not ex, f'ambiguous exact {stem_norm}'
    pf = [k for k, n in keys.items() if n.startswith(stem_norm)]
    assert len(pf) == 1, f'{stem_norm}: prefix matches {pf}'
    return pf[0]


def build_cluster_table():
    zd = load_redshifts()
    files = sorted(MAP_DIR.glob('result_*.npy'))
    assert len(files) == 56, len(files)
    rows, used = [], []
    for f in files:
        name = f.stem[len('result_'):]
        key = _match(_norm(f.stem), zd)
        used.append(key)
        z = zd[key]
        shape = np.load(f, mmap_mode='r').shape
        assert shape[0] == shape[1], (name, shape)
        npix = shape[0]
        if name in FOV24:
            fov, exp = 24.0, 300
        elif name == 'MACSJ0647b':
            fov, exp = 20.0, 284
        else:
            fov, exp = 20.0, 500
        assert npix == exp, f'{name}: npix {npix} != {exp}'
        pix_arcsec = fov * 60.0 / npix
        da = COSMO.angular_diameter_distance(z).to(u.Mpc).value
        pix_mpc = np.radians(pix_arcsec / 3600.0) * da
        if name == 'Abell 1201':
            unit, fac = 'special_x100', 100.0
        elif name in ALREADY_MPC2:
            unit, fac = 'Msun_Mpc2', 1.0
        else:
            unit, fac = 'Msun_px2', 1.0 / pix_mpc**2
        rows.append(dict(name=name, file=str(f), z=z, npix=npix, fov_arcmin=fov,
                         pix_arcsec=pix_arcsec, pix_mpc=pix_mpc,
                         fwhm_pix=FWHM_ARCSEC / pix_arcsec, unit_in=unit,
                         to_msun_mpc2=fac))
    assert len(set(used)) == 56, 'non-unique key matches'
    return pd.DataFrame(rows)


def load_map(row):
    return np.load(row['file']).astype(np.float64) * row['to_msun_mpc2']

# --- own shape pipeline (scripts/shapes); large work files stay outside the repo
PUBLIC_WL = Path(os.environ.get('PUBLIC_WL', DM_EXT / 'public_wl'))
SHAPES_WORK = Path(os.environ.get('SHAPES_WORK', DM_EXT / 'shapes_work'))
SHAPES_OUT = OUT_DIR / 'shapes'
SHAPES_CALIB = DATA_DIR / 'shapes'          # small calibration tables (tracked)
SHAPES_HSC_RESIDUAL = True                   # apply the HSC-anchored residual m_res and S/N cut (data/shapes/hsc_residual.json); see docs/shape_validation_hsc.md
LOG_DIR = OUT_DIR / 'logs'

# Per-cluster minimum WL radius [Mpc] (inner bins dropped from gt_v2/gt_final by scripts/shapes/rcut.py).
R_INNER_MIN = {'Abell 370': 0.6}   # A370: inner bins contaminated by strong lensing

# --- Tier A analysis sample: clusters excluded from the main hierarchical refit (single source of truth).
# drop_fit.py tag DROP_TAG -> outputs/mainfit/drop_<DROP_TAG>; downstream files carry the suffix '_drop<DROP_TAG>'.
# Env use: MR_DROP / CC_DROP = DROP_ENV, MR_DROPTAG / CC_DROPTAG = DROP_TAG.
DROP_CLUSTERS = ['Cosmos', 'CAMIRA_J1610.3_4325']
DROP_TAG = 'n50'
DROP_ENV = ','.join(DROP_CLUSTERS)


def _watch_old_inputs():
    """During a rerun (env RERUN set by the queue): log each result file made before the START marker that a job reads. It only reports; it never stops a job."""
    import os, sys, time
    from pathlib import Path
    root = Path(__file__).resolve().parent; log = root / 'outputs' / 'logs' / os.environ['RERUN']
    if not (log / 'START').exists(): return
    t0 = (log / 'START').stat().st_mtime; base = os.path.normcase(str(root / 'outputs')) + os.sep; seen = set(); ext = ('.json', '.csv', '.npz', '.npy', '.pkl')

    def hook(event, args):
        if event != 'open': return
        try:
            f, mode = args[0], args[1]
            if not isinstance(f, (str, os.PathLike)) or (mode and mode[0] in 'wax'): return
            p = os.path.normcase(os.path.abspath(f))
            if p in seen or not p.startswith(base) or not p.endswith(ext): return
            seen.add(p); t = os.path.getmtime(p)
            if t < t0:
                with open(log / 'old_inputs.txt', 'a', encoding='utf8') as o: o.write(f"{p[len(base):]}\t{time.strftime('%m-%d %H:%M', time.localtime(t))}\t{' '.join(sys.argv)[-120:]}\n")
        except Exception: pass
    sys.addaudithook(hook)


import os as _os
if _os.environ.get('RERUN'): _watch_old_inputs()
