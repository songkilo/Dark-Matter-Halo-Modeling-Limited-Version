"""XMM-Newton public observations near sample clusters (HEASARC xmmmaster (XSA TAP down)); no data download.
python scripts/xmm_search.py  -> data/xray/xmm_obsids.csv"""
import sys, io, math, time
from pathlib import Path
import pandas as pd, requests
from astropy.io.votable import parse_single_table
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
import config
D = Path(config.__file__).resolve().parent / 'data'
cov = pd.read_csv(D / 'shear_coverage.csv'); ch = pd.read_csv(D / 'xray' / 'chandra_obsids.csv')
has = set(ch[ch.passes_filter == 1].cluster)
R = 15.0  # arcmin
HEA = 'https://heasarc.gsfc.nasa.gov/xamin/vo/tap/sync'   # XSA TAP (nxsa.esac.esa.int) was not available; HEASARC xmmmaster mirrors it
MJD_NOW = 61374   #
def q(ra, dec):
    r = requests.post(HEA, data=dict(REQUEST='doQuery', LANG='ADQL', QUERY=
        f"SELECT * FROM xmmmaster WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{ra},{dec},{R/60}))"), timeout=120)
    r.raise_for_status()
    if 'QUERY_STATUS" value="ERROR' in r.text: raise RuntimeError(r.text[-300:])
    try: return parse_single_table(io.BytesIO(r.content)).to_table().to_pandas()
    except IndexError: return pd.DataFrame()     # zero rows -> VOTable without table
rows = []
for _, c in cov.iterrows():
    for k in range(3):
        try: df = q(c.ra, c.dec); break
        except Exception as e: df = None; err = str(e)[:80]; time.sleep(5 * (k + 1))
    if df is None: print('FAIL', c['name'], err); continue
    for _, o in df.iterrows():
        ra, de = o['ra'], o['dec']
        off = math.degrees(math.acos(min(1, math.sin(math.radians(de)) * math.sin(math.radians(c.dec)) + math.cos(math.radians(de)) * math.cos(math.radians(c.dec)) * math.cos(math.radians(ra - c.ra))))) * 60
        pn = o['pn_time'] if pd.notna(o['pn_time']) and o['pn_time'] > 0 else 0
        rows.append(dict(cluster=c['name'], obsid=str(o['DataLinkID']).zfill(10), exp_ks=round(next((float(v) for v in (pn, o['estimated_exposure'], o['duration'], o['scheduled_duration']) if pd.notna(v) and v > 0), float('nan')) / 1e3, 1),
                         instrument_mode=f"EPIC-pn {str(o['pn_mode']).strip()}" if pn else f"MOS1 {str(o['mos1_mode']).strip()}",
                         offset_arcmin=round(off, 2), has_public_chandra=int(c['name'] in has),
                         public=int(pd.notna(o['public_date']) and float(o['public_date']) <= MJD_NOW), pi=o['pi_lname']))
out = pd.DataFrame(rows).sort_values(['has_public_chandra', 'cluster', 'offset_arcmin']); out.to_csv(D / 'xray' / 'xmm_obsids.csv', index=False)
pub = out[out.public == 1]
print(len(out), 'obs;', out.cluster.nunique(), 'clusters; public:', len(pub), '; no-Chandra clusters with public XMM:', sorted(pub[pub.has_public_chandra == 0].cluster.unique()))
