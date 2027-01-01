"""Build per-cluster HSC Y3 cutouts: shape-catalogue columns + DNNZ/Mizuki/DEmP photo-z (+ DNNZ-PDF derived columns).
usage: python -P scripts/hsc_y3_cutouts.py FIELD   (needs y3_cache/FIELD.npz and y3_tracts/FIELD/*_pz.fits.xz)
Joins on object_id.  PDF-derived: pz_gt_zl01 = P(z > z_l+0.1) and sigcrit_inv_pdf = <Sigma_crit^-1(z_l,z)>_P(z) [Mpc^2/Msun]."""
import sys, lzma, re, numpy as np, pandas as pd
from pathlib import Path
from astropy.io import fits
from astropy.table import Table
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
import config, shear_cat as SC
H = config.DM_EXT / 'hsc'; CUT = H / 'cutouts'; CUT.mkdir(exist_ok=True)
PZCOLS = (['object_id', 'i_ra', 'i_dec'] + [f'{k}_photoz_{s}' for k in ('dnnz', 'demp', 'mizuki') for s in ('best', 'mean', 'median', 'mode', 'mc', 'std_best', 'conf_best', 'risk_best')]
          + ['dnnz_photoz_err68_min', 'dnnz_photoz_err68_max', 'dnnz_photoz_err95_min', 'dnnz_photoz_err95_max'])
SHAPE = ['i_ra', 'i_dec', 'object_id', 'i_hsmshaperegauss_e1', 'i_hsmshaperegauss_e2', 'i_hsmshaperegauss_derived_sigma_e',
         'i_hsmshaperegauss_derived_rms_e', 'i_hsmshaperegauss_derived_weight', 'i_hsmshaperegauss_derived_shear_bias_m',
         'i_hsmshaperegauss_derived_shear_bias_c1', 'i_hsmshaperegauss_derived_shear_bias_c2', 'i_hsmshaperegauss_resolution',
         'i_apertureflux_10_mag', 'hsc_y3_zbin', 'b_mode_mask']


def read_hdu(path, ext=1, cols=None):
    with lzma.open(path) as z:
        h = fits.open(z); d = h[ext].data
        return {c: np.array(d[c]) for c in (cols or d.columns.names)}


def load_pz(field):
    tabs = []
    for p in sorted((H / 'y3_tracts' / field).glob('*_pz.fits.xz')):
        t = read_hdu(p, cols=PZCOLS); t['tract'] = np.full(len(t['object_id']), int(p.name.split('_')[0])); tabs.append(pd.DataFrame(t).rename(columns={'i_ra': 'pz_ra', 'i_dec': 'pz_dec'}))
    return pd.concat(tabs, ignore_index=True).drop_duplicates('object_id')


def pdf_cols(tracts, ids, z_l, field):
    """DNNZ PDFs for the given object_ids -> (pz_gt_zl01, sigcrit_inv_pdf); NaN where PDF file missing."""
    pg = np.full(len(ids), np.nan); sc = np.full(len(ids), np.nan)
    ids = np.asarray(ids)
    for tr in np.unique(tracts):
        p = H / 'y3_tracts' / field / f'{tr}_pz_pdf_dnnz.fits.xz'
        if not p.exists(): continue
        with lzma.open(p) as z:
            h = fits.open(z); pid = np.array(h[1].data['ID']); P = np.array(h[1].data['PDF'], float); zb = np.array(h['BINS'].data['BINS'], float)
        S = SC.sigcrit_inv(z_l, zb)
        o = np.argsort(pid); sel = np.where(tracts == tr)[0]
        k = np.searchsorted(pid[o], ids[sel]); k = np.clip(k, 0, len(pid) - 1); ok = pid[o][k] == ids[sel]
        Pk = P[o][k[ok]]; Pk = Pk / np.maximum(Pk.sum(1, keepdims=True), 1e-30)
        pg[sel[ok]] = Pk[:, zb > z_l + 0.1].sum(1); sc[sel[ok]] = Pk @ S
    return pg, sc


def make(field, clusters, out=CUT):
    d = np.load(H / 'y3_cache' / f'{field}.npz'); pz = load_pz(field)
    ra, dec = d['i_ra'], d['i_dec']; res = []
    for _, c in clusters.iterrows():
        Dl = SC.d_ang(c.z); rad = min(60 / 60, np.degrees(4.0 / Dl))
        x, y = SC.tangent_offsets(ra, dec, c.ra, c.dec)
        m = np.hypot(x, y) < np.radians(rad)
        if m.sum() == 0: continue
        t = pd.DataFrame({k: d[k][m] for k in SHAPE})
        t = t.merge(pz, on='object_id', how='left')
        pg, sc = pdf_cols(t['tract'].fillna(-1).astype(int).values, t['object_id'].values, c.z, field)
        t['pz_gt_zl01'] = pg; t['sigcrit_inv_pdf'] = sc
        fn = re.sub(r'[^A-Za-z0-9_.+-]', '_', c['name'])
        tab = Table.from_pandas(t); tab.meta.update(CLUSTER=c['name'], Z_L=float(c.z), RA0=float(c.ra), DEC0=float(c.dec), FIELD=field)
        tab.write(out / f'{fn}.fits', overwrite=True); res.append((c['name'], len(t), int(t.dnnz_photoz_best.notna().sum())))
    return res


if __name__ == '__main__':
    cov = pd.read_csv(H / 'coverage_hsc_y3.csv'); field = sys.argv[1]
    cl = cov[(cov.field == field) & (cov.ann_cov > 0.05)][['name', 'z']].merge(pd.read_csv(ROOT / 'data' / 'shear_coverage.csv')[['name', 'ra', 'dec']], on='name')
    for r in make(field, cl): print(r)
