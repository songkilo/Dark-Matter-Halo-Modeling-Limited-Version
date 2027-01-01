"""Resample CFHT MegaPipe / CADC stack cutouts (own_imaging/<cl>/*.fits, all 0.186"/px, PHOTZP 30) onto one north-up TAN
grid centred on the cluster:   python scripts/shapes/mosaic.py <cl> [--halfwidth_arcmin 17]
Per output pixel the deepest input (header EXPTIME) wins (no averaging -> a single noise level / PSF per pixel; seams are sharp).
Cubic spline resampling (same pixel scale, so only sub-pixel interpolation). Pixels with no data are 0 (masked by the pipeline).
Output: SHAPES_WORK/mosaics/<cl>.fits (+ <cl>_depth.fits with the EXPTIME of the winning input, + <cl>_wgt.fits weight mosaic).
Weight: the CADC *weight* cutout of the winning input (bilinear) if downloaded, else an inverse-variance map estimated from the science
cutout itself (sigma-clipped rms in 64-px boxes, masked img==0; est_weight). <cl>.json records which inputs used which."""
import argparse, json, re, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
import config
from astropy.io import fits
from astropy.wcs import WCS
from scipy.ndimage import map_coordinates

IMG_DIR = config.SHAPES_WORK.parent / 'own_imaging'
PIX = 0.186


def complete(f):
    try:
        with fits.open(f, memmap=True) as h:
            hd = h[0].header
            need = abs(hd['BITPIX']) // 8 * hd['NAXIS1'] * hd['NAXIS2']
            _ = h[0].data[-1, -1]
        return f.stat().st_size >= need and not f.name.endswith('.part')
    except Exception:
        return False


def wgt_file(f):
    """downloaded weight cutout matching science cutout f (same dir, same pixel box) or None"""
    k = f.name.replace('.fits_x', '.weight.fits.fz_x')
    g = f.with_name(k)
    return g if g.exists() and complete(g) else None


def est_weight(sub, valid, box=64):
    """inverse-variance map 1/rms^2 from the image: sigma-clipped (3 sigma, 3 iter) std per box x box block over valid pixels,
    bilinear-upsampled; 0 where invalid. Blocks with <25% valid pixels take the global median rms."""
    from scipy.ndimage import zoom
    ny, nx = sub.shape; by, bx = -(-ny // box), -(-nx // box)
    r = np.full((by, bx), np.nan, np.float32)
    for i in range(by):
        for j in range(bx):
            v = sub[i * box:(i + 1) * box, j * box:(j + 1) * box][valid[i * box:(i + 1) * box, j * box:(j + 1) * box]]
            if v.size < 0.25 * box * box:
                continue
            m, sd = np.median(v), 1.4826 * np.median(np.abs(v - np.median(v)))
            for _ in range(3):
                k = np.abs(v - m) < 3 * sd
                if k.sum() < 50:
                    break
                m, sd = v[k].mean(), v[k].std()
            r[i, j] = sd
    r[np.isnan(r)] = np.nanmedian(r) if np.isfinite(r).any() else 1.0
    rr = zoom(r, (box, box), order=1, mode='nearest')[:ny, :nx]
    rr = np.pad(rr, ((0, max(ny - rr.shape[0], 0)), (0, max(nx - rr.shape[1], 0))), mode='edge')
    return np.where(valid, 1.0 / np.maximum(rr, 1e-6) ** 2, 0).astype(np.float32)


def target_wcs(ra, dec, half_arcmin):
    n = int(round(half_arcmin * 60 / PIX)) * 2
    w = WCS(naxis=2)
    w.wcs.ctype = ['RA---TAN', 'DEC--TAN']; w.wcs.crval = [ra, dec]; w.wcs.crpix = [n / 2 + 0.5, n / 2 + 0.5]
    w.wcs.cd = [[-PIX / 3600, 0], [0, PIX / 3600]]
    return w, n


def build(name, ra, dec, half_arcmin, files=None, out=None):
    files = files or sorted(p for p in (IMG_DIR / name).glob('*.fits') if 'weight' not in p.name and complete(p))
    wo, n = target_wcs(ra, dec, half_arcmin)
    img = np.zeros((n, n), np.float32); wgt = np.zeros((n, n), np.float32); depth = np.zeros((n, n), np.float32)
    srcs = []
    for f in files:
        h = fits.getheader(f)
        srcs.append((float(h.get('EXPTIME', 0)), f))
    srcs.sort()                                        # ascending: deeper overwrites
    used = []
    gy, gx = np.mgrid[0:n:32, 0:n:32]                 # coarse output grid (pixel centres, 0-based), linear interp afterwards
    gy = np.r_[np.arange(0, n, 32), n - 1]; gx = gy.copy()
    for et, f in srcs:
        with fits.open(f, memmap=True) as hd:
            hh = hd[0].header; wi = WCS(hh); ny, nx = hh['NAXIS2'], hh['NAXIS1']
            Y, X = np.meshgrid(gy, gx, indexing='ij')
            ra_, de_ = wo.all_pix2world(X, Y, 0)
            xi, yi = wi.all_world2pix(ra_, de_, 0)
            ok = (xi > -2) & (xi < nx + 1) & (yi > -2) & (yi < ny + 1)
            if not ok.any():
                continue
            # bbox in input pixels
            x0, x1 = max(int(np.floor(xi[ok].min())) - 8, 0), min(int(np.ceil(xi[ok].max())) + 9, nx)
            y0, y1 = max(int(np.floor(yi[ok].min())) - 8, 0), min(int(np.ceil(yi[ok].max())) + 9, ny)
            sub = np.array(hd[0].data[y0:y1, x0:x1], np.float32)
        wf = wgt_file(f); wsub = None
        if wf is not None:
            with fits.open(wf, memmap=True) as hw:
                if hw[0].data.shape == (ny, nx):
                    wsub = np.array(hw[0].data[y0:y1, x0:x1], np.float32)
        valid = np.isfinite(sub) & (sub != 0)
        if valid.sum() < 1e4:
            continue
        sub = np.where(valid, sub, 0).astype(np.float32)
        wsrc = 'cadc' if wsub is not None else 'est'
        wsub = np.where(valid, np.nan_to_num(wsub), 0).astype(np.float32) if wsub is not None else est_weight(sub, valid)
        from scipy.interpolate import RegularGridInterpolator
        fx = RegularGridInterpolator((gy, gx), xi, method='linear'); fy = RegularGridInterpolator((gy, gx), yi, method='linear')
        # output rows that can intersect this input
        rows = np.where(ok.any(1))[0]; r0, r1 = max(gy[rows.min()] - 40, 0), min(gy[rows.max()] + 40, n - 1)
        cols = np.where(ok.any(0))[0]; c0, c1 = max(gx[cols.min()] - 40, 0), min(gx[cols.max()] + 40, n - 1)
        cx = np.arange(c0, c1 + 1)
        for rs in range(int(r0), int(r1) + 1, 512):
            ry = np.arange(rs, min(rs + 512, int(r1) + 1))
            P = np.stack(np.meshgrid(ry, cx, indexing='ij'), -1).reshape(-1, 2)
            xs = fx(P).reshape(len(ry), len(cx)) - x0; ys = fy(P).reshape(len(ry), len(cx)) - y0
            inb = (xs >= 2) & (xs <= sub.shape[1] - 3) & (ys >= 2) & (ys <= sub.shape[0] - 3)
            if not inb.any():
                continue
            v = map_coordinates(valid.astype(np.float32), [ys, xs], order=1, mode='constant', cval=0.0)
            good = inb & (v > 0.999)
            # also require no invalid pixel in the 5x5 stencil: dilate via min over neighbours handled by v>0.999 + margin
            if not good.any():
                continue
            val = map_coordinates(sub, [ys, xs], order=3, mode='constant', cval=0.0, prefilter=True)
            wv = map_coordinates(wsub, [ys, xs], order=1, mode='constant', cval=0.0)
            wblk = wgt[ry[0]:ry[-1] + 1, c0:c1 + 1]; wblk[good] = wv[good]
            blk = img[ry[0]:ry[-1] + 1, c0:c1 + 1]; dblk = depth[ry[0]:ry[-1] + 1, c0:c1 + 1]
            blk[good] = val[good]; dblk[good] = et
        used.append((f.name, et, wsrc))
    out = Path(out) if out else config.SHAPES_WORK / 'mosaics' / f'{name}.fits'
    out.parent.mkdir(parents=True, exist_ok=True)
    hdr = wo.to_header(); hdr['MAGZP'] = (30.0, 'MegaPipe PHOTZP'); hdr['CLUSTER'] = name
    hdr['NINPUT'] = len(used)
    fits.PrimaryHDU(img, hdr).writeto(out, overwrite=True)
    fits.PrimaryHDU(wgt, hdr).writeto(out.with_name(out.stem + '_wgt.fits'), overwrite=True)
    fits.PrimaryHDU(depth, hdr).writeto(out.with_name(out.stem + '_depth.fits'), overwrite=True)
    cov = (img != 0)
    summ = dict(cluster=name, out=str(out), n=n, covered_frac=float(cov.mean()), inputs=used,
                exptime_median=float(np.median(depth[cov])) if cov.any() else 0.0)
    json.dump(summ, open(out.with_suffix('.json'), 'w'), indent=1)
    return summ


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cluster'); ap.add_argument('--halfwidth_arcmin', type=float, default=None)
    a = ap.parse_args()
    from shapes import clusters
    c = clusters.OWN[a.cluster]
    print(build(a.cluster, c['ra'], c['dec'], a.halfwidth_arcmin or c['half_arcmin']))
