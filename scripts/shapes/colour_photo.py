"""Colour-based background probability for own CFHT shape catalogues (no new r imaging needed):
   build g/i/z/u mosaics on the r grid from DM_external/own_imaging_bands/<cl>/<b>/, 2" aperture photometry at the shape-catalogue (x,y),
   train a gradient-boosted classifier on LS-photo-z-matched galaxies (label: z_med>z_l+dz & z_l68>z_l) using colours only (no mag),
   write data/photoz_col/<cl>.fits (row-aligned with <cl>_shapes.fits: p_bg, mags, matched flag, cv purity at thresholds).
   python scripts/shapes/colour_photo.py <cl> [--dz 0.1]"""
import argparse, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
import config
from astropy.io import fits
from astropy.table import Table
from scipy.spatial import cKDTree
from shapes import clusters, mosaic
BANDS = config.SHAPES_WORK.parent / 'own_imaging_bands'
OUT = config.DATA_DIR / 'photoz_col'
RAP = 1.0 / 0.186   # 2" diameter aperture, px

def band_mosaic(cl, b):
    f = config.SHAPES_WORK / 'mosaics' / f'{cl}_{b}.fits'
    if not f.exists():
        files = sorted(p for p in (BANDS / cl / b).glob('*.fits') if mosaic.complete(p))
        if not files: return None
        o = clusters.OWN[cl]; mosaic.build(cl, o['ra'], o['dec'], o['half_arcmin'], files=files, out=f)
    return f

def aper(img, x, y):
    """2" aperture flux and local-rms error (sky-annulus std * sqrt(npix)); x,y 0-based"""
    from photutils.aperture import CircularAperture, CircularAnnulus, aperture_photometry
    p = np.c_[x, y]; fl = aperture_photometry(img, CircularAperture(p, RAP))['aperture_sum'].value
    ann = CircularAnnulus(p, 12, 25); m = ann.to_mask('center'); sky = np.full(len(x), np.nan); rms = np.full(len(x), np.nan)
    for i, mk in enumerate(ann.to_mask('center')):
        d = mk.get_values(img); d = d[d != 0]
        if d.size > 100:
            s = np.median(d); sd = 1.4826 * np.median(np.abs(d - s)); sky[i] = s; rms[i] = sd
    n = np.pi * RAP ** 2
    return fl - sky * n, rms * np.sqrt(n)

def mags(fl, er, zp=30.0):
    snr = fl / er; lim = zp - 2.5 * np.log10(2 * er)
    m = np.where(snr >= 2, zp - 2.5 * np.log10(np.maximum(fl, 1e-9)), lim)   # <2 sigma -> 2-sigma upper limit (colour = limit)
    return m, snr

def main(cl, dz=0.1, bands='gri', thr=(0.5, 0.7, 0.8, 0.9)):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import cross_val_predict
    o = clusters.OWN[cl]; zl = clusters.CLUSTERS[cl]['z']
    t = fits.getdata(config.SHAPES_OUT / f'{cl}_shapes.fits'); x, y = np.asarray(t['x'], float), np.asarray(t['y'], float)
    M = {}; S = {}
    for b in bands:
        f = config.SHAPES_WORK / 'mosaics' / f'{cl}.fits' if b == 'r' else band_mosaic(cl, b)
        if f is None: continue
        img = fits.getdata(f).astype(np.float32); fl, er = aper(img, x, y); M[b], S[b] = mags(fl, er)
        cov = np.isfinite(er) & (er > 0) & np.array([img[min(max(int(round(yy)), 0), img.shape[0] - 1), min(max(int(round(xx)), 0), img.shape[1] - 1)] != 0 for xx, yy in zip(x, y)])
        S[b] = np.where(cov, S[b], np.nan); print(cl, b, 'covered frac', round(float(cov.mean()), 2), 'S/N>=2 frac', round(float(np.nanmean(S[b] >= 2)), 2), flush=True)
    bs = [b for b in 'ugriz' if b in M]; pairs = [(a, b) for a, b in zip(bs[:-1], bs[1:])]
    X = np.c_[[M[a] - M[b] for a, b in pairs]].T; ok = np.all(np.isfinite(X), 1) & np.all([np.isfinite(S[b]) for b in bs], 0)
    # LS labels
    pz = Table.read(config.DATA_DIR / 'photoz_ls' / f'{cl}.fits'); pz = pz[(pz['type'] != 'PSF') & np.isfinite(pz['z_phot_median'])]
    f_ = np.cos(np.radians(o['dec'])); d, j = cKDTree(np.c_[pz['ra'] * f_, pz['dec']]).query(np.c_[t['ra'] * f_, t['dec']])
    mt = d * 3600 < 1.0; zm = np.where(mt, np.asarray(pz['z_phot_median'])[j], np.nan); lo = np.where(mt, np.asarray(pz['z_phot_l68'])[j], np.nan)
    lab = (zm > zl + dz) & (lo > zl); tr = mt & ok & (np.asarray(t['flags']) == 0) & (np.asarray(t['mag']) < 23.5)
    clf = HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.08, l2_regularization=1.0)
    pcv = cross_val_predict(clf, X[tr], lab[tr], cv=5, method='predict_proba')[:, 1]
    info = dict(cluster=cl, bands=bs, n_train=int(tr.sum()), frac_bg_train=float(lab[tr].mean()), thr={})
    for th in thr:
        s = pcv > th; info['thr'][str(th)] = dict(purity=float(lab[tr][s].mean()) if s.any() else None, completeness=float(s[lab[tr]].mean()) if lab[tr].any() else None, n=int(s.sum()))
    clf.fit(X[tr], lab[tr]); p = np.full(len(x), np.nan); p[ok] = clf.predict_proba(X[ok])[:, 1]
    p[tr] = np.nan; pcvfull = np.full(len(x), np.nan); pcvfull[np.where(tr)[0]] = pcv; p = np.where(tr, pcvfull, p)   # training rows use out-of-fold p
    out = Table(dict(p_bg=p.astype(np.float32), matched=mt, ls_bg=lab & mt, **{f'mag_{b}': M[b].astype(np.float32) for b in bs}, **{f'snr_{b}': S[b].astype(np.float32) for b in bs}))
    OUT.mkdir(exist_ok=True); out.write(OUT / f'{cl}.fits', overwrite=True)
    json.dump(info, open(config.SHAPES_OUT / f'{cl}_colour_train.json', 'w'), indent=1); print(json.dumps(info))

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cluster'); ap.add_argument('--dz', type=float, default=0.1); ap.add_argument('--bands', default='gri'); a = ap.parse_args(); main(a.cluster, a.dz, a.bands)
