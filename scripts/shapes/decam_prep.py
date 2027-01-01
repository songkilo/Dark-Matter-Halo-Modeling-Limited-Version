"""NOIRLab DECam community-pipeline stack (osi image / osw weight / osd dq mask, 9 tile HDUs) -> SHAPES_WORK/mosaics/<name>.fits + _wgt.fits.
   python scripts/shapes/decam_prep.py <name> <dir> <osi file> [--half 20.5]   (cluster ra/dec/z from shapes.clusters.CLUSTERS)
Cuts the box out of the single tile that fully contains it (no resampling: keeps the PSF); weight = osw with dq != 0 -> 0."""
import argparse, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
import config
from astropy.io import fits
from astropy.wcs import WCS
from shapes import clusters

def main(name, d, osi, half):
    c = clusters.CLUSTERS[name]; d = Path(d); out = config.SHAPES_WORK / 'mosaics' / f'{name}.fits'; out.parent.mkdir(parents=True, exist_ok=True)
    fw, fd = d / osi.replace('_osi_', '_osw_'), d / osi.replace('_osi_', '_osd_')
    with fits.open(d / osi) as hi, fits.open(fw) as hw, fits.open(fd) as hd:
        P = hi[0].header; best = None
        for k in range(1, len(hi)):
            h = hi[k].header; w = WCS(h); ny, nx = h['NAXIS2'], h['NAXIS1']
            x, y = w.all_world2pix(c['ra'], c['dec'], 0); hp = half * 60 / (abs(h['CD1_1']) * 3600)
            m = min(x - hp, nx - 1 - (x + hp), y - hp, ny - 1 - (y + hp))
            if best is None or m > best[0]: best = (m, k, int(round(x)), int(round(y)), int(round(hp)))
        m, k, x, y, hp = best; print('tile hdu', k, 'margin px', round(m), 'hp', hp)
        x0, x1, y0, y1 = max(x - hp, 0), min(x + hp, hi[k].header['NAXIS1']), max(y - hp, 0), min(y + hp, hi[k].header['NAXIS2'])
        sl = (slice(y0, y1), slice(x0, x1))
        img = np.array(hi[k].data[sl], np.float32); wgt = np.array(hw[k].data[sl], np.float32); dq = np.array(hd[k].data[sl])
        wgt[(dq != 0) | ~np.isfinite(wgt) | ~np.isfinite(img)] = 0; img[wgt == 0] = 0
        hdr = WCS(hi[k].header)[sl].to_header(); hdr['MAGZP'] = (float(P['MAGZPT']), 'DECam CP MAGZPT (counts)'); hdr['FWHM'] = P.get('FWHM'); hdr['EXPTIME'] = P.get('EXPTIME')
        hdr['NCOMBINE'] = P.get('NCOMBINE'); hdr['CLUSTER'] = name
    fits.PrimaryHDU(img, hdr).writeto(out, overwrite=True); fits.PrimaryHDU(wgt, hdr).writeto(out.with_name(out.stem + '_wgt.fits'), overwrite=True)
    print(out, img.shape, 'valid frac', float((wgt > 0).mean()))

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('name'); ap.add_argument('dir'); ap.add_argument('osi'); ap.add_argument('--half', type=float, default=20.5)
    a = ap.parse_args(); main(a.name, a.dir, a.osi, a.half)
