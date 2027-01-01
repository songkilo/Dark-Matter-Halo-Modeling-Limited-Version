"""Path A: calibrated individual-galaxy shear catalogues -> radially binned tangential/cross shear.
Units Mpc, Msun.  Cosmology from config.COSMO (Planck18).  No data are downloaded here.

Internal catalogue convention (one `ShearCatalog` per cluster):
  ra, dec [deg]; e1, e2 (raw shape measurements); w (shape weight); sens (per-galaxy sensitivity so that
  <e_i> = sens_i * g + c_i, with g the reduced shear); c1, c2 additive bias; z_phot and/or sigcrit_inv
  [Mpc^2/Msun] (precomputed <Sigma_crit^-1>); sigma_e (optional per-component rms of e incl. weights' noise).
Sign / frame convention (internal): x = east offset (ra - ra0) cos(dec0), y = north; phi = atan2(y, x);
  e_t = -(e1 cos2phi + e2 sin2phi),  e_x = (e1 sin2phi - e2 cos2phi)  -> a tangentially aligned lens
  gives e1 < 0 for a source due east.  Survey adapters must bring raw e1,e2 to THIS frame (flip flags).
"""
import sys
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import astropy.units as u
import astropy.constants as const

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import config

# c^2/(4 pi G) in Msun/Mpc
SIGCRIT_PREF = float((const.c ** 2 / (4 * np.pi * const.G)).to(u.Msun / u.Mpc).value)


def sigcrit_inv(z_l, z_s):
    """Sigma_crit^-1 [Mpc^2/Msun] for scalar z_l, array z_s (zero where z_s <= z_l)."""
    z_s = np.atleast_1d(np.asarray(z_s, float))
    out = np.zeros_like(z_s)
    ok = z_s > z_l
    Dl = config.COSMO.angular_diameter_distance(z_l).to(u.Mpc).value
    Ds = config.COSMO.angular_diameter_distance(z_s[ok]).to(u.Mpc).value
    Dls = config.COSMO.angular_diameter_distance(z_l, z_s[ok]).to(u.Mpc).value
    out[ok] = Dl * Dls / Ds / SIGCRIT_PREF
    return out


def d_ang(z):
    return float(config.COSMO.angular_diameter_distance(z).to(u.Mpc).value)


@dataclass
class ShearCatalog:
    ra: np.ndarray
    dec: np.ndarray
    e1: np.ndarray
    e2: np.ndarray
    w: np.ndarray
    sens: np.ndarray
    c1: np.ndarray = None
    c2: np.ndarray = None
    z_phot: np.ndarray = None
    sigcrit_inv: np.ndarray = None
    sigma_e: np.ndarray = None
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        n = len(self.ra)
        for k in ('ra', 'dec', 'e1', 'e2', 'w', 'sens'):
            setattr(self, k, np.asarray(getattr(self, k), float))
        for k in ('c1', 'c2'):
            v = getattr(self, k)
            setattr(self, k, np.zeros(n) if v is None else np.asarray(v, float))
        for k in ('z_phot', 'sigcrit_inv', 'sigma_e'):
            v = getattr(self, k)
            setattr(self, k, None if v is None else np.asarray(v, float))
        assert all(len(getattr(self, k)) == n for k in ('dec', 'e1', 'e2', 'w', 'sens', 'c1', 'c2'))
        assert self.z_phot is not None or self.sigcrit_inv is not None, 'need z_phot or sigcrit_inv'


# ---------------------------------------------------------------- survey adapters (STUBS)
# Each entry: canonical field -> survey column.  Everything marked TODO must be checked against the release
# documentation before use; nothing here has been run on real survey data.
SURVEYS = {
    # HSC-SSP PDR3 Year-3 shape catalogue (Li+2022 PASJ 74, 421, arXiv:2107.00136; flat files rev-20240508).
    # e1,e2 = (1-q^2)/(1+q^2)(cos2phi, sin2phi), phi = PA of the major axis in SKY coordinates (north +y, east +x)
    # (Li+2022 Eq.1) == the internal convention here, so NO flip is needed (verified on real data, see
    # data/hsc_shear_README.md).  Calibration (Li+2022 Eqs.3-8): g = [sum w e /(2R sum w) - c_hat]/(1+m_hat),
    # R = 1 - sum w rms_e^2 / sum w; the per-galaxy 'derived' columns are m_i and c_alpha,i = a_i e_PSF (shear units).
    # Photo-z is NOT in the shape file: join <tract>_pz.fits.xz (object_id) -> dnnz_photoz_best etc.
    'hsc': dict(ra='i_ra', dec='i_dec', e1='i_hsmshaperegauss_e1', e2='i_hsmshaperegauss_e2',
                w='i_hsmshaperegauss_derived_weight', m='i_hsmshaperegauss_derived_shear_bias_m',
                c1='i_hsmshaperegauss_derived_shear_bias_c1', c2='i_hsmshaperegauss_derived_shear_bias_c2',
                rms_e='i_hsmshaperegauss_derived_rms_e', sigma_e='i_hsmshaperegauss_derived_sigma_e',
                z_phot='dnnz_photoz_best'),
    # DES Y3 metacalibration (Gatti+2021): official hdf5 DESY3_metacal_v03-004.h5 group catalog/unsheared (column names from
    # the DES release cats.yaml/example.py).  NOT run on real data (the 312 GB file was not retrievable, see
    # data/des_kids_shear_README.md); sign convention UNVERIFIED.  'z_bin' = SOMPZ bhat (0..3) from DESY3_sompz_v0.50.h5.
    'des_y3': dict(ra='ra', dec='dec', e1='e_1', e2='e_2', w='weight', R11='R11', R22='R22', z_bin='bhat',
                   z_phot=None),
    # KiDS-1000 SOM-gold WL catalogue KiDS_DR4.1_ugriZYJHKs_SOM_gold_WL_cat.fits (Giblin+2021), real column names.
    # e1,e2 are raw lensfit (no m or c correction); weight = recalibrated lensfit inverse variance; Z_B = BPZ peak.
    # m per Z_B bin (Giblin Table 1) and c per bin (weighted mean e) are applied in from_table via shear_des_kids.
    # Own KSB+ shapes (scripts/shapes, outputs/shapes/<cluster>_shapes.fits): e1,e2 = PSF-corrected reduced-shear estimates
    # (already g, not distortion) in the internal sky frame (x east, y north); weight = 1/(sigma_int^2+sigma_g^2);
    # sens = 1+m(S/N,size) from image simulations (docs/shape_pipeline.md); sigma_e = sqrt(sigma_int^2+sigma_g^2) per component.
    # z_phot is NOT in the shape file: attach it from the cluster photo-z catalogue (scripts/shapes/analyze_cluster.py).
    'own_subaru': dict(ra='ra', dec='dec', e1='e1', e2='e2', w='weight', sens='sens', sigma_e='sigma_e', z_phot='z_phot'),
    'kids1000': dict(ra='ALPHA_J2000', dec='DELTA_J2000', e1='e1', e2='e2', w='weight', z_phot='Z_B'),
}


def from_table(tab, survey, z_l=None, flip_e1=False, flip_e2=False, m_global=None, c_global=(0.0, 0.0),
               R_selection=0.0, mask=None, z_col=None):
    """Adapt a mapping/DataFrame `tab` (column access tab[name]) to a ShearCatalog for `survey`.

    flip_e1/flip_e2 default to False and MUST be set after reading each survey's sign convention
    (HSC: no flip, Li+2022 Eq.1 sky frame == internal frame; TODO DES Y3: e_2 frame; KiDS: e2 negated internally, verified).
    `mask` (bool array) subsets rows first; `z_col` overrides the photo-z column name (HSC default dnnz_photoz_best).
    """
    s = SURVEYS[survey]
    sel = slice(None) if mask is None else np.asarray(mask, bool)
    g = lambda k: np.asarray(tab[s[k]], float)[sel] if s.get(k) else None
    e1, e2 = g('e1'), g('e2')
    e1 = -e1 if flip_e1 else e1
    e2 = -e2 if flip_e2 else e2
    meta = dict(survey=survey, flip_e1=flip_e1, flip_e2=flip_e2)
    if survey == 'hsc':
        # Li+2022 Eq.(5),(8): per-galaxy R_i = 1 - rms_e_i^2, so sum_i w_i*sens_i = 2 R_bin (1+m) sum_i w_i for any bin.
        # c_alpha is in SHEAR units -> e-units c_e = 2 R_i c_i (so bin_shear's sum w(e - c_e)/sum w sens = Eq.8).
        # Selection bias (Li+2022 3.1.4/ Li+2023) is NOT applied (PSF-moment columns absent from the public flat file).
        R = 1 - g('rms_e') ** 2
        m = g('m')
        sens = 2 * R * (1 + m)
        w = g('w')
        sig = 1 / np.sqrt(w)   # w = 1/(sigma_e^2 + rms_e^2) (Li+2022 Eq.4) => per-component total variance is 1/w
        c1, c2 = 2 * R * g('c1'), 2 * R * g('c2')
        zc = z_col or s['z_phot']
        zp = tab[zc] if zc in tab else (tab['z_phot'] if 'z_phot' in tab else None)
        zp = None if zp is None else np.asarray(zp, float)[sel]
    elif survey == 'own_subaru':
        # e = g-estimator with <e> = sens*g (sens = 1 + m_cal); additive bias not applied (consistent with 0 in sims, see doc)
        w = g('w'); sens = g('sens'); sig = g('sigma_e')
        zp = tab['z_phot'] if 'z_phot' in tab else None
        zp = None if zp is None else np.asarray(zp, float)[sel]
        c1 = c2 = None
    elif survey == 'des_y3':
        # metacal: <e_i> = (R_gamma,ii + R_S,ii) g_i, then /(1+m_bin) (MacCrann+22).  R_selection: scalar or per-bin array
        # (from the 1p/1m/2p/2m catalogues, dg=0.01); m_global: per-bin array (default DES_M_UNVERIFIED).  c = 0 (none in Y3).
        import shear_des_kids as K
        zb = np.asarray(tab[s['z_bin']])[sel].astype(int)
        m = K.DES_M_UNVERIFIED if m_global is None else np.asarray(m_global, float)
        Rs = np.asarray(R_selection, float)
        Rs = Rs[zb] if Rs.ndim else Rs
        sens = (0.5 * (g('R11') + g('R22')) + Rs) * (1 + m[zb])
        w = g('w').copy()
        if z_l is not None:        # clean background: bin lower edge >= z_l + 0.1 (Myles+22)
            w[~(K.DES_ZEDGES_NOMINAL[zb] >= z_l + 0.1)] = 0.0
        c1, c2, sig = np.zeros_like(e1), np.zeros_like(e1), None
        zp = np.asarray(tab['z_phot'], float)[sel] if 'z_phot' in tab else None
        meta['z_bin'] = zb
    elif survey == 'kids1000':
        # lensfit: <e_i> = (1+m_bin) g_i + c_i,bin ; c_bin = weighted mean e (kids1000_calib.json).  Sigma_crit^-1 from the SOM
        # n(z) of each Z_B bin; only bins with lower edge >= z_l + 0.1 get w>0 (else all bins).  m_global: optional per-bin override; c_global=(0,0) (default) means use the stored per-bin c.
        import shear_des_kids as K
        if z_l is None:
            raise ValueError('kids1000 adapter needs z_l (SOM n(z) Sigma_crit^-1 and bin selection)')
        zbk = g('z_phot'); b = K.kids_bin(zbk)
        m = K.KIDS_M if m_global is None else np.asarray(m_global, float)
        cb1, cb2 = K.kids_c_bin() if (c_global is None or tuple(c_global) == (0.0, 0.0)) else (np.full(5, c_global[0]), np.full(5, c_global[1]))
        use = K.kids_usable_bins(z_l)
        sc_bin = K.kids_sigcrit_inv_bin(z_l, sigcrit_inv)
        bb = np.clip(b, 0, 4)
        w = np.where((b >= 0) & use[bb], g('w'), 0.0)
        meta.update(m_bin=m.tolist(), bins_used=use.tolist(), c_bin1=cb1.tolist(), c_bin2=cb2.tolist())
        e2 = -e2   # KiDS raw lensfit e2 has the opposite sign to the internal (east,north) frame: VERIFIED: Giblin+21 (A&A 645,A105) Eq.1 phi measured CCW from pixel x-axis (east on the left => mirror of (east,north) frame: e1 same, e2 flips); data: default beats raw e2 on A2744/A1835/A1773/A1750/A2811 (scripts/kids_sign_test.py)
        meta['kids_e2_negated_internally'] = True
        return ShearCatalog(g('ra'), g('dec'), e1, e2, w, 1 + m[bb], cb1[bb], -cb2[bb], zbk, sc_bin[bb], None, meta)
    else:
        raise KeyError(survey)
    return ShearCatalog(g('ra'), g('dec'), e1, e2, w, sens, c1, c2,
                        None if zp is None else np.asarray(zp, float), None, sig, meta)


# ---------------------------------------------------------------- geometry + binning
def tangent_offsets(ra, dec, ra0, dec0):
    """Gnomonic (tangent-plane) offsets in radians (x east, y north)."""
    a, d, a0, d0 = np.radians(ra), np.radians(dec), np.radians(ra0), np.radians(dec0)
    cosc = np.sin(d0) * np.sin(d) + np.cos(d0) * np.cos(d) * np.cos(a - a0)
    x = np.cos(d) * np.sin(a - a0) / cosc
    y = (np.cos(d0) * np.sin(d) - np.sin(d0) * np.cos(d) * np.cos(a - a0)) / cosc
    return x, y


@dataclass
class ShearData:
    """Galaxy-level selected arrays + radial-bin summaries (everything the likelihood needs)."""
    z_l: float
    R: np.ndarray            # Mpc, per galaxy
    sc_inv: np.ndarray       # Mpc^2/Msun, per galaxy
    ws: np.ndarray           # w * sens (model-side weights)
    bin_idx: np.ndarray      # 0..nb-1
    edges: np.ndarray
    R_bin: np.ndarray        # weighted mean radius per bin
    g_t: np.ndarray
    g_x: np.ndarray
    err: np.ndarray
    n_gal: np.ndarray
    null_chi2: float = np.nan
    null_dof: int = 0
    n_sel: int = 0


def bin_shear(cat, z_l, ra0, dec0, rmin=0.25, rmax=3.0, nbins=12, dz=0.1, zs_min=None):
    """Select sources (z_phot > z_l + dz, or sigcrit_inv > 0), compute e_t, e_x, bin and propagate shape noise."""
    Dl = d_ang(z_l)
    x, y = tangent_offsets(cat.ra, cat.dec, ra0, dec0)
    R = np.hypot(x, y) * Dl
    phi = np.arctan2(y, x)
    sc = cat.sigcrit_inv if cat.sigcrit_inv is not None else None
    if sc is None:
        sc = sigcrit_inv(z_l, cat.z_phot)
    sel = (R >= rmin) & (R < rmax) & (cat.w > 0) & (sc > 0)
    if cat.z_phot is not None:
        sel &= cat.z_phot > (z_l + dz if zs_min is None else zs_min)
    # TODO P(z)-based selection (e.g. sum_{z>z_l+dz} P(z) > 0.9-0.95) and P(z)-averaged <Sigma_crit^-1> via sigcrit_inv column
    c2p, s2p = np.cos(2 * phi), np.sin(2 * phi)
    et = -(cat.e1 * c2p + cat.e2 * s2p)
    ex = cat.e1 * s2p - cat.e2 * c2p
    ct = -(cat.c1 * c2p + cat.c2 * s2p)
    cx = cat.c1 * s2p - cat.c2 * c2p
    et, ex, ct, cx, R, sc, w, sens = (a[sel] for a in (et, ex, ct, cx, R, sc, cat.w, cat.sens))
    sig = cat.sigma_e[sel] if cat.sigma_e is not None else np.full(len(R), np.sqrt(np.average(ex ** 2, weights=w)))
    edges = np.geomspace(rmin, rmax, nbins + 1)
    bi = np.clip(np.searchsorted(edges, R, side='right') - 1, 0, nbins - 1)
    S = lambda a: np.bincount(bi, a, minlength=nbins)
    ws = w * sens
    den = S(ws)
    g_t = S(w * (et - ct)) / den
    g_x = S(w * (ex - cx)) / den
    err = np.sqrt(S(w ** 2 * sig ** 2)) / den
    Rb = S(w * R) / S(w)
    d = ShearData(z_l, R, sc, ws, bi, edges, Rb, g_t, g_x, err, np.bincount(bi, minlength=nbins), n_sel=len(R))
    d.null_chi2, d.null_dof = float(np.sum((g_x / err) ** 2)), nbins
    return d
