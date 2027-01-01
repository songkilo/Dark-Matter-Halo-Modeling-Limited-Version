"""DES Y3 (metacal) and KiDS-1000 (lensfit) calibration helpers used by the des_y3 / kids1000 adapters in shear_cat.py.
Units Mpc, Msun.  See data/des_kids_shear_README.md for sources, columns and the calibration recipe."""
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / 'data'

# ------------------------------------------------------------------ KiDS-1000
# Giblin+2021 (A&A 645, A105) Table 1: tomographic Z_B bins and shear calibration correction m (+- sigma_m).
KIDS_ZB_EDGES = np.array([0.1, 0.3, 0.5, 0.7, 0.9, 1.2])
KIDS_M = np.array([-0.009, -0.011, -0.015, 0.002, 0.007])
KIDS_M_ERR = np.array([0.019, 0.020, 0.017, 0.012, 0.010])
# additive bias c_i per bin = weighted mean e_i over the full N+S gold sample (Giblin+2021 Sect. 2.3 / Asgari+2021):
# computed from the whole catalogue by scripts/dl_kids_cutouts.py and stored here; zeros if the file is absent.
KIDS_CALIB_JSON = DATA / 'kids1000_calib.json'
KIDS_NZ_CSV = DATA / 'kids1000_som_nz.csv'      # SOM-calibrated n(z) per bin (Hildebrandt+2021), 0.05-wide bins


def kids_bin(z_b):
    """0..4 tomographic index from Z_B (0.1<Z_B<=0.3, ...); -1 outside 0.1<Z_B<=1.2."""
    z_b = np.asarray(z_b, float)
    i = np.searchsorted(KIDS_ZB_EDGES, z_b, side='left') - 1
    return np.where((z_b > KIDS_ZB_EDGES[0]) & (z_b <= KIDS_ZB_EDGES[-1]), i, -1)


def kids_c_bin():
    if KIDS_CALIB_JSON.exists():
        d = json.loads(KIDS_CALIB_JSON.read_text())
        return np.array(d['c1']), np.array(d['c2'])
    return np.zeros(5), np.zeros(5)


def kids_nz():
    d = np.loadtxt(KIDS_NZ_CSV, delimiter=',', skiprows=1)
    zc = d[:, 0] + 0.025
    p = d[:, 1:] / d[:, 1:].sum(axis=0)
    return zc, p


def kids_sigcrit_inv_bin(z_l, sigcrit_inv_func):
    """<Sigma_crit^-1>[Mpc^2/Msun] per tomographic bin from the SOM n(z) (zero weight below the lens)."""
    zc, p = kids_nz()
    sc = sigcrit_inv_func(z_l, zc)
    return (p * sc[:, None]).sum(axis=0)


def kids_usable_bins(z_l, dz=0.1):
    """Bins whose lower Z_B edge is >= z_l + dz (clean background sample)."""
    return KIDS_ZB_EDGES[:-1] >= z_l + dz - 1e-9


# ------------------------------------------------------------------ DES Y3
# Gatti+2021: metacal shape catalogue hdf5 DESY3_metacal_v03-004.h5, groups catalog/{unsheared,sheared_1p,...};
# selection arrays in DESY3_indexcat.h5 (index/select, index/select_1p ...); tomographic bin 'bhat' in
# DESY3_sompz_v0.50.h5 (catalog/sompz/unsheared/bhat, 0..3).  Calibration (destest.MetaCalib):
#   <e_i> = (R_gamma,ii + R_S,ii) g_i ,  R_S from the 1p/1m/2p/2m catalogues (dg = 0.01),  then divide by (1+m_bin).
DES_COLUMNS = dict(ra='ra', dec='dec', e1='e_1', e2='e_2', R11='R11', R22='R22', w='weight',
                   z_bin='bhat')
DES_ZEDGES_NOMINAL = np.array([0.0, 0.358, 0.631, 0.872, 1.3])     # lower edges used for lens-source cut (Myles+2021)
# Y3 shear-calibration m per tomographic bin: MacCrann+2022 (Table 5 'final'); values below are RECALLED and
# UNVERIFIED in this run (the arXiv text extraction was ambiguous) -- override with verified numbers.
DES_M_UNVERIFIED = np.array([-0.0063, -0.0198, -0.0241, -0.0369])
