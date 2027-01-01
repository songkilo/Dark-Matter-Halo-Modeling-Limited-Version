"""Cluster / instrument registry for the shape pipeline.  Add a cluster = add one dict entry (paths come from config)."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import config

W = config.PUBLIC_WL
# Instrument defaults used only when the FITS header does not provide the value (header wins for pixel scale / WCS).
INSTRUMENTS = {
    'suprime_rc': dict(zp=27.46,  # AB zero point, CLASH Subaru readme table (R_C, 'all_readme.txt'); not in the FITS header
                       seeing_arcsec=0.74, sat_adu=None, desc='Subaru Suprime-Cam R_C CLASH coadd (SWarp, LANCZOS4)'),
    'suprime_rc_m0416': dict(zp=27.43, seeing_arcsec=0.60, sat_adu=None,   # MACS0416 readme R_c row (2010 epoch, 2400 s, FWHM 0.60")
                             desc='Subaru Suprime-Cam R_C CLASH coadd, MACS0416 2010 (SWarp)'),
    'hsc_i': dict(zp=27.0, seeing_arcsec=0.6, sat_adu=None, desc='HSC-SSP PDR3 Wide i coadd (0.168"/px; zp from FLUXMAG0 = 27.0)'),
    'megacam_mp': dict(zp=30.0,  # CFHT MegaPipe/CADC stacks: header PHOTZP = 30 (flux normalised); mosaic.py writes it as MAGZP
                       seeing_arcsec=0.8, sat_adu=None, desc='CFHT MegaCam MegaPipe stack cutouts resampled by mosaic.py (0.186"/px)'),
    'decam_stack': dict(zp=25.2, seeing_arcsec=1.2, sat_adu=None, desc='DECam community-pipeline stack (NOIRLab ADA), cutout of one tile by decam_prep.py; MAGZP from header MAGZPT'),
    'megacam_r': dict(zp=30.0, seeing_arcsec=0.7, sat_adu=None, desc='CFHT MegaCam (placeholder: set zp from header MAGZP)'),
}

CLUSTERS = {
    'A209': dict(instrument='suprime_rc', z=0.206, ra=22.9703, dec=-13.6147,   # data/shear_coverage.csv (Sesame)
                 image=W / 'A209/hlsp_clash_subaru_suprimecam_a209_rc_2001-v20120703_sw.fits',
                 weight=W / 'A209/hlsp_clash_subaru_suprimecam_a209_rc_2001-v20120703_sw-weight.fits',
                 photoz=W / 'A209/hlsp_clash_subaru_suprimecam_a209_photoz-cat.txt'),
    'A209_2010': dict(instrument='suprime_rc', z=0.206, ra=22.9703, dec=-13.6147,   # same field, independent 2010 epoch
                      image=W / 'A209/hlsp_clash_subaru_suprimecam_a209_rc_2010-v20120813_sw.fits',
                      weight=W / 'A209/hlsp_clash_subaru_suprimecam_a209_rc_2010-v20120813_sw-weight.fits',
                      photoz=W / 'A209/hlsp_clash_subaru_suprimecam_a209_photoz-cat.txt'),
}
CLUSTERS['MACS0416'] = dict(instrument='suprime_rc_m0416', z=0.397, ra=64.03492, dec=-24.07244,   # data/shear_coverage.csv (Sesame)
                            image=W / 'MACSJ0416/hlsp_clash_subaru_suprimecam_macs0416_rc_2010-v20120711_sw.fits',
                            weight=W / 'MACSJ0416/hlsp_clash_subaru_suprimecam_macs0416_rc_2010-v20120711_sw-weight.fits',
                            photoz=W / 'MACSJ0416/hlsp_clash_subaru_suprimecam_macs0416_photoz-cat.txt')

# HSC-SSP PDR3 Wide i-band coadd tiles around A1689 (external validation against HSC Y3 shapes). Tiles overlap by 50%;
# hsc_validate.py runs each tile on its own Voronoi cell (nearest tile centre) so galaxies are not duplicated.
HSC_DIR = config.SHAPES_WORK.parent / 'hsc' / 'a1689_images'   # DM_external/hsc/a1689_images
# HSC mask planes counted as bad: BAD0 SAT1 INTRP2 CR3 EDGE4 NO_DATA8 BRIGHT_OBJECT9 CROSSTALK10 UNMASKEDNAN12 SENSOR_EDGE15
HSC_BAD_BITS = (0, 1, 2, 3, 4, 8, 9, 10, 12, 15)
for _r in (0, 1):
    for _c in (0, 1, 2):
        CLUSTERS[f'A1689_HSC_r{_r}c{_c}'] = dict(
            instrument='hsc_i', z=0.1832, ra=197.87292, dec=-1.34111, hdu=1, mask_hdu=2, var_hdu=3, bad_bits=HSC_BAD_BITS,
            image=HSC_DIR / f'a1689_i_coadd_tile_r{_r}c{_c}.fits')


# Own imaging: CFHT MegaPipe cutouts downloaded to DM_external/own_imaging/<dir>/ (CADC weight cutouts or image-estimated weights, no photo-z). mosaic.py resamples the
# complete cutouts onto one grid -> SHAPES_WORK/mosaics/<name>.fits.  (z, ra, dec: data/shear_coverage.csv; half_arcmin ~ 3 Mpc radius + 1.5')
OWN = {
    'A1758':             dict(z=0.279, ra=203.13375, dec=50.51028, band='r', half_arcmin=12.9),
    'A2218':             dict(z=0.176, ra=248.975,   dec=66.21667, band='g', half_arcmin=17.7),
    'Abell0773':         dict(z=0.217, ra=139.46375, dec=51.72222, band='g', half_arcmin=15.3),
    'Abell1602':         dict(z=0.1968, ra=190.86792, dec=27.286,   band='r', half_arcmin=17.7),
    'abell851':          dict(z=0.407, ra=145.755,   dec=46.9982,  band='r', half_arcmin=10.4),
    'Cl_1324+3011':      dict(z=0.755, ra=201.20091, dec=30.19276, band='r', half_arcmin=8.1),
    'Cl_1429+4241':      dict(z=0.92,  ra=217.2743,  dec=42.6867,   band='r', half_arcmin=7.7),
    'CL0016+1609':       dict(z=0.546, ra=4.64098,   dec=16.43796, band='r', half_arcmin=9.1),
    'Cl0024':            dict(z=0.395, ra=6.64875,   dec=17.16278, band='r', half_arcmin=10.6),
    'CL1137.5+3000':     dict(z=0.959, ra=174.37461, dec=30.0025,     band='r', half_arcmin=7.6),
    'CL1350.0+6007':     dict(z=0.801, ra=207.70229, dec=60.11853, band='g', half_arcmin=8.0),
    'MACSJ0454.1-0300':  dict(z=0.538, ra=73.54542,  dec=-3.01861, band='r', half_arcmin=9.1),
    'MACSJ1108.8+0906':  dict(z=0.465, ra=167.23042, dec=9.10028,  band='r', half_arcmin=9.8),
    'MACSJ1621.3+3810':  dict(z=0.465, ra=245.35625, dec=38.16194, band='r', half_arcmin=9.8),
    'PSZ2_G091.83+26.11': dict(z=0.822, ra=277.78354, dec=62.24809, band='r', half_arcmin=9.3),
    'RX_J0826.1+2625':   dict(z=0.351, ra=126.54,    dec=26.4149,  band='g', half_arcmin=11.3),
}
# NOIRLab DECam CP stacks (decam_prep.py -> mosaics/<name>.fits): name -> cluster
for _n, _c in {'A868_r': dict(z=0.154, ra=146.36708, dec=-8.6475), 'A868_g': dict(z=0.154, ra=146.36708, dec=-8.6475), 'A868_z': dict(z=0.154, ra=146.36708, dec=-8.6475)}.items():
    CLUSTERS[_n] = dict(instrument='decam_stack', z=_c['z'], ra=_c['ra'], dec=_c['dec'], photoz=None,
                        image=config.SHAPES_WORK / 'mosaics' / f'{_n}.fits', weight=config.SHAPES_WORK / 'mosaics' / f'{_n}_wgt.fits')
OWN['A2142'] = dict(z=0.091, ra=239.6103, dec=27.2311, band='g', half_arcmin=31.0)   # CADC MegaPipe g cutouts in DM_external/cadc_megapipe_A2142
for _n, _c in OWN.items():
    CLUSTERS[_n] = dict(instrument='megacam_mp', z=_c['z'], ra=_c['ra'], dec=_c['dec'], band=_c['band'], photoz=None,
                        image=config.SHAPES_WORK / 'mosaics' / f'{_n}.fits', weight=config.SHAPES_WORK / 'mosaics' / f'{_n}_wgt.fits')


# HSC-SSP PDR3 Wide single 0.3 deg grizy cutouts for the raw-route clusters (scripts/raw/hsc_fetch_band.py -> DM_external/raw_imaging/<stem>/<stem>_<b>_coadd.fits)
_RAW = config.SHAPES_WORK.parent / 'raw_imaging'
for _stem, _z, _ra, _dec in (('A370', 0.375, 39.96042, -1.58556), ('ACTJ0022', 0.805, 5.55417, -0.60939), ('ACTJ0215', 0.865, 33.86875, 0.51036)):
    CLUSTERS[_stem + '_HSC'] = dict(instrument='hsc_i', z=_z, ra=_ra, dec=_dec, hdu=1, mask_hdu=2, var_hdu=3, bad_bits=HSC_BAD_BITS, image=_RAW / _stem / f'{_stem}_i_coadd.fits')

# Rollout clusters (scripts/rollout/prep.py writes outputs/shapes/rollout_registry.json: stem -> image, weight, z, ra, dec, zp, seeing)
_RO = config.SHAPES_OUT / 'rollout_registry.json'
if _RO.exists():
    import json
    for _n, _c in json.load(open(_RO)).items():
        INSTRUMENTS['ro_' + _n] = dict(zp=_c['zp'], seeing_arcsec=_c['seeing'], sat_adu=None, desc=_c['desc'])
        CLUSTERS[_n] = dict(instrument='ro_' + _n, z=_c['z'], ra=_c['ra'], dec=_c['dec'], photoz=None, image=Path(_c['image']), weight=Path(_c['weight']))
        OWN[_n] = dict(z=_c['z'], ra=_c['ra'], dec=_c['dec'], half_arcmin=_c['half_arcmin'])
