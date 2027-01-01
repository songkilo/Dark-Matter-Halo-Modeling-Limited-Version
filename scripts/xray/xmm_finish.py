"""Package SAS products of one pn obsid into the layout sb_profile_fit.load_obs_dir expects.
usage: xmm_finish.py WORKDIR OUTDIR FLARE_CUT   -> OUT/{0.5-2_thresh.img, 0.5-2_thresh.expmap (seconds), bkg.img (0), ptsrc.reg, meta.txt}
Exposure stays in seconds (vignetted, relative to on-axis); xmm_expconv.py multiplies by the on-axis band-mean ARF (cm^2)."""
import sys
from pathlib import Path
import numpy as np
from astropy.io import fits
def write_bkg(O):
    """bkg.img = 0.5 x (outer-FOV level counts/exposure) x exposure: gives the fitter a nonzero S_bkg_ref so its free constant fc scales it (0.5-4x)."""
    d = fits.getdata(O / '0.5-2_thresh.img').astype(float); ex = fits.getdata(O / '0.5-2_thresh.expmap').astype(float)
    hd = fits.getheader(O / '0.5-2_thresh.img')
    yy, xx = np.indices(d.shape); rr = np.hypot(xx - d.shape[1] / 2, yy - d.shape[0] / 2)
    pix = abs(hd.get('CDELT1', 4 / 3600.0)) * 3600.0
    m = (ex > 0.1 * ex.max()) & (rr * pix > 540.0) & (rr * pix < 900.0)      # 9-15 arcmin from image centre
    m &= d <= 3                                   # clip point sources (fc is free anyway)
    b0 = float(d[m].sum() / ex[m].sum()) if m.sum() > 100 else 0.0
    fits.PrimaryHDU(0.5 * b0 * ex, hd).writeto(O / 'bkg.img', overwrite=True); print('bkg level ct/s/pix', b0, 'npix', int(m.sum()))
if sys.argv[1] == '--bkg':
    write_bkg(Path(sys.argv[2])); sys.exit()
W, O, cut = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
img = fits.open(W / 'img.fits'); hd = img[0].header; d = np.asarray(img[0].data, float)
fits.PrimaryHDU(d, hd).writeto(O / '0.5-2_thresh.img', overwrite=True)
ex = fits.getdata(W / 'exp.fits').astype(float)
fits.PrimaryHDU(ex, hd).writeto(O / '0.5-2_thresh.expmap', overwrite=True)
write_bkg(O)
# point sources: box.fits X_IMA/Y_IMA are 1-based image pixels; radius 30" in pixels (4"/pix)
rad = 30.0 / abs(hd.get('CDELT1', hd.get('CD1_1', 4 / 3600.0)) * 3600.0)
b = fits.getdata(W / 'box.fits', 1)
with open(O / 'ptsrc.reg', 'w') as f:
    for x, y in zip(b['X_IMA'], b['Y_IMA']):
        f.write(f'circle({x:.2f},{y:.2f},{rad:.2f})\n')
ev = fits.open(W / 'clean.evt'); h = ev['EVENTS'].header; gti = ev['STDGTI'].data if 'STDGTI' in ev else None
live = float(np.sum(gti['STOP'] - gti['START'])) if gti is not None else float(h.get('LIVETIME', h.get('TELAPSE', 0)))
(O / 'meta.txt').write_text(f"RA_TARG={h.get('RA_OBJ', h.get('RA_NOM'))}\nDEC_TARG={h.get('DEC_OBJ', h.get('DEC_NOM'))}\nLIVETIME={live}\n"
                            f"INSTRUME=EPN\nFLARE_CUT_ct_s={cut}\nOBS_ID={h.get('OBS_ID')}\nEXPOSURE_header={h.get('EXPOSURE')}\n")
print('packaged', O, 'img sum', d.sum(), 'ptsrc', len(b))
