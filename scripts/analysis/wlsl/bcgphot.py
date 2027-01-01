"""Measured BCG photometry for the 20 SL clusters: Legacy Surveys DR10 tractor (+photo_z) cone around the cluster centre (NOIRLab Data Lab TAP),
BCG = brightest (z-band) non-PSF galaxy within 250 kpc with z_phot within 0.08(1+z) of the cluster z and r-z red. Output outputs/analysis/wlsl/bcg_phot.csv.
Stellar mass: L_W1 (AB from flux_w1 nanomaggies, W1 Vega->AB +2.699, M_sun,W1(Vega)=3.24) x M/L_W1; z-band cross-check. python bcgphot.py"""
import sys, io, time, urllib.request, urllib.parse, warnings; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent)); warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lib, config
from astropy.table import Table
from astropy.cosmology import Planck18 as cos
TAP = 'https://datalab.noirlab.edu/tap/sync'
def tap(q):
    d = urllib.parse.urlencode(dict(REQUEST='doQuery', LANG='ADQL', FORMAT='csv', QUERY=q)).encode()
    for k in range(4):
        try: return Table.read(io.BytesIO(urllib.request.urlopen(urllib.request.Request(TAP, d), timeout=600).read()), format='ascii.csv').to_pandas()
        except OSError:
            if k == 3: raise
            time.sleep(20 * 2 ** k)
def q(rel, ra, dec, r):
    w = r / np.cos(np.radians(dec))
    return tap(f"SELECT t.ra,t.dec,t.type,t.flux_r,t.flux_z,t.flux_w1,t.flux_w2,t.flux_ivar_w1,t.shape_r,t.sersic,t.mw_transmission_z,t.mw_transmission_w1,p.z_phot_median FROM ls_{rel}.tractor t LEFT JOIN ls_{rel}.photo_z p ON t.ls_id=p.ls_id "
               f"WHERE t.brick_primary=1 AND t.dec BETWEEN {dec-r} AND {dec+r} AND t.ra BETWEEN {ra-w} AND {w+ra} AND t.flux_z>3")
if __name__ == '__main__':
    sc = pd.read_csv(config.DATA_DIR / 'shear_coverage.csv'); sc['k'] = sc.name.map(config._norm); rows = []
    for n in lib.sl_clusters():
        r = sc[sc.k == config._norm(n)].iloc[0]; kpc = cos.kpc_proper_per_arcmin(r.z).value / 60
        for rel in ('dr10', 'dr9'):
            try: t = q(rel, r.ra, r.dec, 4.2 / 60 * 1.0)
            except Exception as e: print(n, rel, 'fail', str(e)[:80]); continue
            if len(t) > 20: break
        if len(t) <= 20: rows.append(dict(cluster=n, z=r.z, ok=False)); print(n, 'no data'); continue
        sep = np.hypot((t.ra - r.ra) * np.cos(np.radians(r.dec)), t.dec - r.dec) * 3600 * kpc
        m = (sep < 250) & (t.type != 'PSF') & t.flux_z.gt(0) & (np.abs(t.z_phot_median.astype(float).fillna(r.z) - r.z) < 0.08 * (1 + r.z)) & ((-2.5 * np.log10(t.flux_r.clip(lower=1e-3) / t.flux_z)) > 0.3)
        c = t[m].assign(sep=sep[m]).sort_values('flux_z', ascending=False).iloc[0]
        mz = 22.5 - 2.5 * np.log10(c.flux_z) + 2.5 * np.log10(max(c.mw_transmission_z, .5)) ; w1 = 22.5 - 2.5 * np.log10(c.flux_w1) + 2.5 * np.log10(max(c.mw_transmission_w1, .5)) if c.flux_w1 > 0 else np.nan
        dm = cos.distmod(r.z).value; Mw1 = w1 - 2.699 - dm; LW1 = 10 ** (-0.4 * (Mw1 - 3.24))          # AB -> Vega: W1_vega = W1_AB - 2.699
        Mz = mz - dm; LZ = 10 ** (-0.4 * (Mz - 4.50))
        re_kpc = c.shape_r * kpc if np.isfinite(c.shape_r) else np.nan
        rows.append(dict(cluster=n, z=r.z, ok=True, rel=rel, sep_kpc=c.sep, type=c.type, m_z=mz, m_w1_ab=w1, r_z=-2.5 * np.log10(c.flux_r / c.flux_z), w1_snr=c.flux_w1 * np.sqrt(max(c.flux_ivar_w1, 0)), logL_w1=np.log10(LW1) if LW1 > 0 else np.nan, logL_z=np.log10(LZ), Re_kpc=re_kpc, sersic=c.sersic, n_nearby=int(m.sum())))
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(lib.OUT / 'bcg_phot.csv', index=False)      # run kcorr_w1.py afterwards: rest-frame W1 luminosities
