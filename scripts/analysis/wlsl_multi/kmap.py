"""Azimuthally averaged mean kappa(<R) (-> M_2D) at 5 radii from public SL kappa maps, per cluster x team, scaled to z_s=2 (project cosmology).
Maps: FF/CLASH hlsp are normalised to D_ls/D_s = 1.  Output: outputs/analysis/wlsl_multi/kdata.json  {cluster: {R_kpc, teams:{team:[kbar]}, centre}}"""
import sys, json, glob, warnings; sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[1] / 'wlsl')); warnings.filterwarnings('ignore')
import numpy as np, lib, mf
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import gaussian_filter
import config
OUTD = lib.ROOT / 'outputs/analysis/wlsl_multi'; MD = lib.ROOT / 'DM_external/sl_models'
MAP = {'A209': 'A209', 'A383': 'Abell 383', 'M1206': 'MACSJ 1206', 'M0647': 'MACSJ0647b', 'M1423': 'MACSJ1423.8+2404', 'A2744': 'Abell2744', 'A370': 'Abell 370',
       'M0416': 'MACS J0416.1-2403', 'M0717': 'MACSJ0717', 'M1149': 'MACSJ1149'}
NR = 5
def radii(thE_as, z):
    dA = config.COSMO.angular_diameter_distance(z).value * 1e3 / 206264.806      # kpc / arcsec
    th = thE_as * dA; hi = min(2 * th, 300.); lo = max(0.5 * th, 20.); lo = min(lo, hi / 2)
    return np.geomspace(lo, hi, NR)
ZS_FILE = {('A383', 'glee'): 2.5765, ('A383', 'lensperfect'): 2.55, ('A383', 'lenstool'): 2.55, ('A383', 'zitrin_ltm'): 2.55}   # CLASH v1 maps at fixed z_s (all others: D_ls/D_s = 1)
def kbar(f, z, Rk, cen=None, zsf=None):
    h = fits.getheader(f); d = np.nan_to_num(fits.getdata(f).astype(float)); w = WCS(h).celestial
    pix = np.sqrt(abs(np.linalg.det(w.pixel_scale_matrix))) * 3600.            # arcsec/pix
    dA = config.COSMO.angular_diameter_distance(z).value * 1e3 / 206264.806; kpp = pix * dA   # kpc / pix
    fl = config.COSMO.angular_diameter_distance_z1z2(z, 2.0).value / config.COSMO.angular_diameter_distance(2.0).value
    d = d * fl / (config.COSMO.angular_diameter_distance_z1z2(z, zsf).value / config.COSMO.angular_diameter_distance(zsf).value if zsf else 1.0)
    if cen is None:
        sm = gaussian_filter(d, 8. / kpp); ny, nx = d.shape; yy, xx = np.indices(d.shape); ok = np.hypot(xx - nx / 2, yy - ny / 2) * kpp < 250
        j = np.argmax(np.where(ok, sm, -1)); cy, cx = np.unravel_index(j, d.shape); cen = w.pixel_to_world_values(cx, cy)
    else:
        cx, cy = w.world_to_pixel_values(*cen)
    yy, xx = np.indices(d.shape); r = np.hypot(xx - cx, yy - cy) * kpp
    out = np.array([d[r < R].mean() if (r < R).sum() > 20 and (cx - R / kpp > 0) and (cy - R / kpp > 0) and (cx + R / kpp < d.shape[1]) and (cy + R / kpp < d.shape[0]) else np.nan for R in Rk])
    return out, np.array(cen, float)
if __name__ == '__main__':
    import pandas as pd
    res = {}
    for k, n in MAP.items():
        fs = sorted(f for f in glob.glob(str(MD / k / '*.fits')) if 'lower_res' not in f)
        if len(fs) < 2: print(k, 'only', len(fs), 'maps'); continue
        D = lib.load(n, 'nfw'); z = float(D['z']); th = float(D['thE'][0]); Rk = radii(th, z)
        # common centre = median of team smoothed-peak positions
        cens = np.array([kbar(f, z, Rk, None, ZS_FILE.get((k, __import__('pathlib').Path(f).stem)))[1] for f in fs]); cen = np.median(cens, 0)
        dA = config.COSMO.angular_diameter_distance(z).value * 1e3 / 206264.806
        off = np.hypot((cens[:, 0] - cen[0]) * np.cos(np.radians(cen[1])), cens[:, 1] - cen[1]) * 3600 * dA
        teams = {__import__('pathlib').Path(f).stem: kbar(f, z, Rk, cen, ZS_FILE.get((k, __import__('pathlib').Path(f).stem)))[0].tolist() for f in fs}
        res[k] = dict(name=n, z=z, thE=th, R_kpc=Rk.tolist(), teams=teams, centre=cen.tolist(), peak_off_kpc=off.tolist())
        print(k, n, 'z', round(z, 3), 'thE', th, 'R', np.round(Rk), 'peak offsets kpc', np.round(off))
        for t, v in teams.items(): print('   ', t, np.round(v, 2))
    json.dump(res, open(OUTD / 'kdata.json', 'w'), indent=1)
