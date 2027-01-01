"""Fetch Legacy Surveys photo-z (Zhou+ ; DESI LS DR10 else DR9) around a cluster from NOIRLab Data Lab TAP -> data/photoz_ls/<cl>.fits
   python scripts/shapes/ls_photoz.py <cluster> [--probe]"""
import sys, io, time, argparse, urllib.request, urllib.parse
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
import config
from astropy.table import Table
from shapes import clusters
OUT = config.DATA_DIR / 'photoz_ls'
TAP = 'https://datalab.noirlab.edu/tap/sync'

def tap(q):
    d = urllib.parse.urlencode(dict(REQUEST='doQuery', LANG='ADQL', FORMAT='csv', QUERY=q)).encode()
    for k in range(5):                      # transient 5xx / network errors: retry with backoff
        try: return Table.read(io.BytesIO(urllib.request.urlopen(urllib.request.Request(TAP, d), timeout=900).read()), format='ascii.csv')
        except OSError:                     # URLError/HTTPError/timeout
            if k == 4: raise
            time.sleep(30 * 2 ** k)

def query(rel, ra, dec, r_deg):
    w = r_deg / np.cos(np.radians(dec))
    # DR10 photo_z has the i-band-augmented columns; z_phot_median/l68/u68/std are the (grz+W1W2) PDF summaries
    return tap(f"SELECT t.ra,t.dec,t.type,t.mag_r,t.mag_z,t.maskbits,p.z_phot_median,p.z_phot_mean,p.z_phot_std,p.z_phot_l68,p.z_phot_u68 "
               f"FROM ls_{rel}.tractor t JOIN ls_{rel}.photo_z p ON t.ls_id=p.ls_id WHERE t.brick_primary=1 AND "
               f"t.dec BETWEEN {dec-r_deg} AND {dec+r_deg} AND t.ra BETWEEN {ra-w} AND {ra+w}")

def fetch(name, rel=None, r_arcmin=None):
    c = clusters.CLUSTERS[name]; r = (r_arcmin or clusters.OWN[name]['half_arcmin'] * 1.15) / 60
    for rl in ([rel] if rel else ['dr10', 'dr9']):
        t = query(rl, c['ra'], c['dec'], r)
        if len(t) > 100:
            t.meta['REL'] = rl; OUT.mkdir(exist_ok=True); t.write(OUT / f'{name}.fits', overwrite=True)
            return rl, len(t)
    return None, 0

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('clusters', nargs='+'); a = ap.parse_args()
    for n in a.clusters:
        print(n, *fetch(n), flush=True)
