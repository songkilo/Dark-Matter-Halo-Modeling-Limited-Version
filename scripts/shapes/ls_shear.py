"""LS Tractor shear (Phriksee+2020 calibration) -> per-cluster DeltaSigma with the wl_final.py estimator.
   python scripts/shapes/ls_shear.py [cluster ...] [--e2sign -1] [--magcut 21] [--calib divide|multiply|none] [--tag _gt_ls_tractor]
Cuts: type EXP/DEV (SIMP/REX excluded as Phriksee; SER uncalibrated -> excluded), mag_z<magcut, 1+m>0.5 (Yao+2020), maskbits clean, ivar>0, z_phot_l68>z_l.
1+m = a0 exp(-a1 r_g mag_z)/log10(mag_z) (Phriksee Eq.2, CS82 coefficients Table A1); c2 = b0+b1 mag+b2 mag^2 (Eq. A5); weight 1/(0.27^2+sigma_e^2) via sig."""
import argparse, json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
import config, shear_cat as SC
from astropy.table import Table
from shapes import wl_final as W
LSDIR = config.DM_EXT / 'ls_shear'
OUT = config.SHAPES_OUT
A = {'EXP': (1.12193, -0.00011), 'DEV': (1.18554, 0.00946)}          # Phriksee Table A1 (CS82)
B = (0.25577, -0.02266, 0.00050)                                     # c2 coefficients, mag_z<21
SIG_INT = 0.27                                                       # Giblin+2021 via Wang+2024
BADMASK = sum(1 << b for b in (1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13))


def load_ls(name, zl, ra0, dec0, magcut=21.0, calib='divide', e2sign=1, e1sign=-1, hard=False, types=('EXP', 'DEV')):
    t = Table.read(LSDIR / f'{W.FNAME(name)}.fits'); rel = t.meta.get('REL', '?')
    ty = np.array(t['type']).astype(str); mz = np.asarray(t['mag_z'], float); rg = np.asarray(t['shape_r'], float)
    fc = np.cos(np.radians(dec0)); Dl = SC.d_ang(zl)
    r = np.hypot((np.asarray(t['ra']) - ra0) * fc, np.asarray(t['dec']) - dec0)
    rdeg = min(float(np.degrees(W.RREF / Dl)), 0.8)   # same cap as ls_shear_fetch.RMAXDEG
    e1, e2 = np.asarray(t['shape_e1'], float), np.asarray(t['shape_e2'], float)
    iv1, iv2 = np.asarray(t['shape_e1_ivar'], float), np.asarray(t['shape_e2_ivar'], float)
    a0 = np.array([A.get(x, (np.nan, np.nan))[0] for x in ty]); a1 = np.array([A.get(x, (np.nan, np.nan))[1] for x in ty])
    opm = a0 * np.exp(-a1 * rg * mz) / np.log10(mz)                  # (1+m)
    c2 = B[0] + B[1] * mz + B[2] * mz ** 2
    med, lo, hi = (np.asarray(t[k], float) for k in ('z_phot_median', 'z_phot_l68', 'z_phot_u68'))
    sig_z = np.maximum((hi - lo) / 2, 0.02)
    base = np.isin(ty, types) & np.isfinite(mz) & (mz < magcut) & np.isfinite(rg) & (rg > 0) & (iv1 > 0) & (iv2 > 0) & ((np.asarray(t['maskbits']) & BADMASK) == 0) & (r <= rdeg)
    base &= np.isfinite(e1) & np.isfinite(e2) & (np.hypot(e1, e2) < 0.95)
    if calib != 'none':
        base &= opm > 0.5
    pzok = base & np.isfinite(med) & np.isfinite(lo) & np.isfinite(sig_z)
    sc = np.zeros(len(e1)); sc[pzok] = W.sc_gauss(zl, med[pzok], sig_z[pzok])
    sel = pzok & (lo > zl)
    if hard:
        sel &= med > zl + 0.1
    if calib == 'divide':   sens = opm.copy()                        # eps_obs = (1+m) eps_true + c (Eq.1; Wang+2024 Eq.4 divides)
    elif calib == 'multiply': sens = 1 / opm                         # literal reading of Eq. A3
    else: sens = np.ones(len(e1))
    cc = c2 if calib != 'none' else np.zeros(len(e1))
    e2c = e2 - cc                                                    # additive c2 in the Tractor frame, then map to sky frame
    sigma_e = np.sqrt(SIG_INT ** 2 + 0.5 * (1 / np.where(iv1 > 0, iv1, np.nan) + 1 / np.where(iv2 > 0, iv2, np.nan)))
    ok = np.isfinite(sens)
    sens = np.where(ok, sens, 1.0)
    return dict(ra=np.asarray(t['ra'], float), dec=np.asarray(t['dec'], float), e1=e1sign * e1, e2=e2sign * e2c, sens=sens, c1=np.zeros(len(e1)), c2=np.zeros(len(e1)),
                sig=np.where(np.isfinite(sigma_e), sigma_e, 1e3), sc=sc, zs=med, sel=sel & ok, ra0=ra0, dec0=dec0, area=('disc', rdeg), n_usable=int(base.sum()),
                n_matched=int(pzok.sum()), n_unmatched_used=0, alpha=None, pzsrc=f'LS {rel} photo_z Gaussian P(z) (median, l68/u68)', rel=rel, mean_opm=float(np.nanmean(opm[sel])) if sel.any() else np.nan,
                mean_e=[float(np.mean(e1sign * e1[sel])), float(np.mean(e2sign * e2c[sel]))] if sel.any() else [np.nan] * 2,
                frac_north=float(np.mean(np.asarray(t['release'])[sel] < 9010)) if False else None)


def run(row, tag, **kw):
    name, zl = row['name'], float(row['z']); src = load_ls(name, zl, float(row['ra']), float(row['dec']), **{k: v for k, v in kw.items() if k != 'write'})
    r = W.measure(src, zl)
    r.update(cluster=name, z_l=zl, route=f"LS Tractor {src['rel']} EXP/DEV (Phriksee+20 calib)", pz_source=src['pzsrc'], n_usable=src['n_usable'], mean_1pm=src['mean_opm'],
             mean_e_resid=src['mean_e'], R_range=[W.RMIN, W.RMAX], settings={k: v for k, v in kw.items() if k != 'write'})
    if kw.get('write', True):
        json.dump(r, open(OUT / f'{W.FNAME(name)}{tag}.json', 'w'), indent=1)
    return r


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('clusters', nargs='*'); ap.add_argument('--e2sign', type=int, default=1); ap.add_argument('--e1sign', type=int, default=-1); ap.add_argument('--magcut', type=float, default=21.0)
    ap.add_argument('--calib', default='divide'); ap.add_argument('--tag', default='_gt_ls_tractor'); ap.add_argument('--nowrite', action='store_true')
    a = ap.parse_args()
    cov = pd.read_csv(config.DATA_DIR / 'shear_coverage.csv').dropna(subset=['ra', 'dec'])
    for n in (a.clusters or list(cov['name'])):
        if not (LSDIR / f'{W.FNAME(n)}.fits').exists():
            print(n, 'no LS file'); continue
        row = cov[cov['name'] == n].iloc[0]
        try:
            r = run(row, a.tag, magcut=a.magcut, calib=a.calib, e2sign=a.e2sign, e1sign=a.e1sign, write=not a.nowrite)
        except Exception as e:
            import traceback; traceback.print_exc(); print(n, 'FAILED', repr(e)[:150]); continue
        print(f"{n}: n={r['n_src']} ({r['n_per_arcmin2']:.1f}/amin2) snr_quad {r['snr_quad']:.1f} lss {r['snr_with_lss']:.1f} chi2x {r['chi2_cross']:.1f}/{r['dof_cross']} boost0 {r['boost'][0]:.2f} 1+m {r['mean_1pm']:.2f}", flush=True)
