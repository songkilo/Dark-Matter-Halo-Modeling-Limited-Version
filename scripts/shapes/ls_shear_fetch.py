"""Fetch LS Tractor shapes + photo-z in a 3 Mpc disc around each cluster from NOIRLab Data Lab TAP -> DM_external/ls_shear/<cl>.fits
   python scripts/shapes/ls_shear_fetch.py [cluster ...]   (default: all in shear_coverage.csv with coords)"""
import sys, io, re, urllib.request, urllib.parse
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
import config, shear_cat as SC
from astropy.table import Table
OUT = config.DM_EXT / 'ls_shear'; OUT.mkdir(parents=True, exist_ok=True)
TAP = 'https://datalab.noirlab.edu/tap/sync'
RMPC = 3.2; RMAXDEG = 0.8   # cap for very low-z clusters (Coma)
FNAME = lambda n: re.sub(r'[^A-Za-z0-9+.\-_]', '_', n).replace(' ', '_')

def tap(q, tries=3):      # TAP sync hangs (Dec 2026); Data Lab queryClient (anonymous) works
    from dl import queryClient as qc
    for k in range(tries):
        try:
            return Table.from_pandas(pd.read_csv(io.StringIO(qc.query(sql=q, fmt='csv'))))
        except Exception as e:
            err = e
    raise err

def query(rel, ra, dec, r_deg):
    return tap(f"SELECT t.ra,t.dec,t.type,t.release,t.shape_r,t.shape_e1,t.shape_e2,t.shape_e1_ivar,t.shape_e2_ivar,t.mag_g,t.mag_r,t.mag_z,t.maskbits,"
               f"t.psfsize_r,t.psfsize_z,p.z_phot_median,p.z_phot_std,p.z_phot_l68,p.z_phot_u68 "
               f"FROM ls_{rel}.tractor t JOIN ls_{rel}.photo_z p ON t.ls_id=p.ls_id WHERE q3c_radial_query(t.ra,t.dec,{ra},{dec},{r_deg}) AND t.brick_primary=1 AND t.type IN ('EXP','DEV','SER')")

def fetch(name, ra, dec, z):
    f = OUT / f'{FNAME(name)}.fits'
    if f.exists():
        return 'cached', len(Table.read(f))
    r = min(np.degrees(RMPC / SC.d_ang(z)), RMAXDEG)
    for rl in ['dr10', 'dr9']:
        t = query(rl, ra, dec, r)
        if len(t) > 200:
            t.meta['REL'] = rl; t.write(f, overwrite=True); return rl, len(t)
    return None, 0

if __name__ == '__main__':
    d = pd.read_csv(config.DATA_DIR / 'shear_coverage.csv').dropna(subset=['ra', 'dec'])
    names = sys.argv[1:] or list(d['name'])
    for n in names:
        r = d[d['name'] == n].iloc[0]
        try:
            print(n, *fetch(n, r['ra'], r['dec'], r['z']), flush=True)
        except Exception as e:
            print(n, 'FAILED', repr(e)[:150], flush=True)
