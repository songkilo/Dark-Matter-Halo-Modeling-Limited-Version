"""Tangential-shear check of a shape catalogue with photo-z background selection:
   python scripts/shapes/analyze_cluster.py A209 [--odds 0.8] [--dz 0.15]
Prints n_gal/arcmin^2, g_t(R) in 8 log bins 0.25-3 Mpc, S/N and cross-shear chi2/dof, writes outputs/shapes/<cl>_gt.json."""
import argparse, json, re, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
import config, shear_cat as SC
from astropy.io import fits
from astropy.table import Table
from scipy.spatial import cKDTree
from shapes import clusters


def load_photoz(fn):
    rows, names = [], {}
    for ln in open(fn):
        m = re.match(r'#\s*(\d+)\s+(\S+)', ln)
        if m:
            names[m.group(2)] = int(m.group(1)) - 1       # column layout differs between clusters (MACS0416 has no V, i)
        if ln.startswith('#') or not ln.strip():
            continue
        rows.append(ln.split())
    a = np.array(rows, float)
    return dict(ra=a[:, names['RA']], dec=a[:, names['Dec']], rc=a[:, names['RC']], zb=a[:, names['zb']], zbmin=a[:, names['zbmin']],
                odds=a[:, names['odds']], tb=a[:, names['tb']], nfdet=a[:, names['nfdet']])


def good_area_fraction(cl, ra0, dec0, rmin, rmax, dl_mpc):
    """Fraction of the annulus (Monte Carlo) inside non-bad pixels of the processed tiles."""
    from shapes.run_cluster import Setup, TILE
    S = Setup(cl)
    rng = np.random.default_rng(0)
    N = 200000
    r = np.sqrt(rng.uniform(rmin ** 2, rmax ** 2, N)) / dl_mpc            # radians
    ph = rng.uniform(0, 2 * np.pi, N)
    dec = dec0 + np.degrees(r * np.sin(ph)); ra = ra0 + np.degrees(r * np.cos(ph)) / np.cos(np.radians(dec0))
    x, y = S.wcs.all_world2pix(ra, dec, 0)
    ok = (x >= 0) & (x < S.nx) & (y >= 0) & (y < S.ny)
    good = np.zeros(N, bool)
    for t in S.tiles:
        z = np.load(S.work / f'tile_{t["id"]:02d}.npz')
        if bool(z['empty']):
            continue
        m = ok & (x >= t['cx0']) & (x < t['cx1']) & (y >= t['cy0']) & (y < t['cy1'])
        if m.any():
            good[m] = ~z['bad'][(y[m] - t['y0']).astype(int), (x[m] - t['x0']).astype(int)]
    return good.mean(), np.pi * (rmax ** 2 - rmin ** 2) / dl_mpc ** 2 * (180 * 60 / np.pi) ** 2   # frac, annulus area arcmin2


def main(name, odds=0.8, dz=0.15, rmin=0.25, rmax=3.0, nbins=8, verbose=True, maglo=22.5, maghi=26.0, zs_eff=0.9, ls=False, boost=True, tag='', snr_min=None, col=None):
    cl = clusters.CLUSTERS[name]
    z_l, ra0, dec0 = cl['z'], cl['ra'], cl['dec']
    tab = fits.getdata(config.SHAPES_OUT / f'{name}_shapes.fits', memmap=False)
    tab = {k: np.asarray(tab[k]).astype(tab[k].dtype.newbyteorder('=')) for k in tab.dtype.names}
    use = tab['flags'] == 0
    if snr_min is not None:   # sensitivity run: replace the LOWSNR (S/N>=20 scheme) cut by snr_min (NOT HSC-validated below 20)
        use = ((tab['flags'] & ~8) == 0) & (np.nan_to_num(tab['snr']) >= snr_min)
    if ls:
        # Legacy Surveys photo-z (Zhou+; data/photoz_ls/<cl>.fits from ls_photoz.py). Background: matched (<=1"), non-PSF, z_med>z_l+dz and
        # z_l68>z_l. Unmatched sources are DROPPED (their z is unknown; keeping them would reinstate the unflagged cluster/foreground dilution).
        pz = Table.read(config.DATA_DIR / 'photoz_ls' / f'{name}.fits'); pz = pz[(pz['type'] != 'PSF') & np.isfinite(pz['z_phot_median'])]
        f = np.cos(np.radians(dec0)); d, j = cKDTree(np.c_[pz['ra'] * f, pz['dec']]).query(np.c_[tab['ra'] * f, tab['dec']])
        mt = d * 3600 < 1.0
        tab['z_phot'] = np.where(mt, np.asarray(pz['z_phot_median'])[j], np.nan)
        lo = np.where(mt, np.asarray(pz['z_phot_l68'])[j], np.nan)
        sel = use & mt & (tab['z_phot'] > z_l + dz) & (lo > z_l)
        if col is not None:   # colour_photo.py: LS-unmatched (fainter) sources enter if classifier P(bg)>col; LS-matched keep LS selection
            cp = Table.read(config.DATA_DIR / 'photoz_col' / f'{name}.fits'); pb = np.asarray(cp['p_bg'], float)
            new = use & ~mt & (pb > col); zs_col = float(np.median(tab['z_phot'][sel]))   # colour-selected sources get the median z of the LS-selected background (assumed)
            tab['z_phot'] = np.where(new, zs_col, tab['z_phot']); sel = sel | new; mt = mt | new
    elif cl.get('photoz') is None:
        # No photo-z (single-band own imaging): magnitude-selected background, ONE assumed effective source redshift zs_eff.
        # Cluster-member/foreground dilution is NOT corrected (no colours) -> g_t amplitude is a lower limit; S/N and the
        # cross-shear null are unaffected by the zs_eff assumption.
        mt = np.isfinite(tab['mag'])
        tab['z_phot'] = np.full(len(tab['ra']), zs_eff)
        sel = use & mt & (tab['mag'] > maglo) & (tab['mag'] < maghi)
    else:
        pz = load_photoz(cl['photoz'])
        # match to photo-z catalogue (1 arcsec)
        f = np.cos(np.radians(dec0))
        tree = cKDTree(np.c_[pz['ra'] * f, pz['dec']])
        d, j = tree.query(np.c_[tab['ra'] * f, tab['dec']])
        mt = (d * 3600 < 1.0)
        zb = np.where(mt, pz['zb'][j], np.nan); od = np.where(mt, pz['odds'][j], 0.0)
        tab['z_phot'] = zb
        sel = use & mt & (od >= odds) & (zb > z_l + dz)
    out = dict(cluster=name, z_l=z_l, odds=odds, dz=dz, n_usable=int(use.sum()), n_matched=int((use & mt).sum()), n_bg=int(sel.sum()), photoz=bool(cl.get('photoz') is not None), maglo=maglo, maghi=maghi, zs_eff=zs_eff,
               calibrated=bool(fits.getheader(config.SHAPES_OUT / f'{name}_shapes.fits', 1)['CALIBRD']))
    cat = SC.from_table(tab, 'own_subaru', z_l=z_l, mask=sel)
    D = SC.bin_shear(cat, z_l, ra0, dec0, rmin=rmin, rmax=rmax, nbins=nbins, dz=dz)
    Dl = SC.d_ang(z_l)
    frac, area_ann = good_area_fraction(name, ra0, dec0, rmin, rmax, Dl)
    out['n_in_annulus'] = int(D.n_sel)
    out['n_gal_per_arcmin2'] = float(D.n_sel / (area_ann * frac))
    out['annulus_good_fraction'] = float(frac)
    err = D.err; gt = D.g_t
    # dilution: radial number-density boost B(R)=n(R)/n(outer 2 bins), per-bin good area (Monte Carlo); applied to g_t, err where B-1>2 sigma_B
    edges = np.geomspace(rmin, rmax, nbins + 1)
    ar = np.array([good_area_fraction(name, ra0, dec0, edges[i], edges[i + 1], Dl) for i in range(nbins)])
    dens = D.n_gal / (ar[:, 0] * ar[:, 1]); ref = D.n_gal[-2:].sum() / (ar[-2:, 0] * ar[-2:, 1]).sum()
    B = dens / ref; sB = B * np.sqrt(1 / np.maximum(D.n_gal, 1) + 1 / D.n_gal[-2:].sum())
    out['boost'] = B.tolist(); out['boost_err'] = sB.tolist()
    if boost and ls:
        fac = np.where((B - 1) > 2 * sB, B, 1.0); out['boost_applied'] = fac.tolist(); gt = gt * fac; err = err * fac; D.g_x = D.g_x * fac
    # amplitude of a 1/R template: A = sum(gt/R/err^2)/sum(1/R^2/err^2)
    T = 1 / D.R_bin
    A = np.sum(gt * T / err ** 2) / np.sum(T ** 2 / err ** 2); sA = 1 / np.sqrt(np.sum(T ** 2 / err ** 2))
    out.update(ls=ls, R_bin=D.R_bin.tolist(), g_t=gt.tolist(), g_x=D.g_x.tolist(), err=err.tolist(), n_bin=D.n_gal.tolist(),
               snr_template_1overR=float(A / sA), snr_quadrature=float(np.sqrt(np.sum((gt / err) ** 2))),
               chi2_cross=float(np.sum((D.g_x / err) ** 2)), dof_cross=int(D.null_dof), chi2_cross_per_dof=float(np.sum((D.g_x / err) ** 2) / D.null_dof), mean_sigcrit_inv=float(np.mean(D.sc_inv)),
               frac_bins_gt_positive=float(np.mean(gt > 0)))
    json.dump(out, open(config.SHAPES_OUT / f'{name}_gt{tag}.json', 'w'), indent=1)
    if verbose:
        print(f'{name}: usable {out["n_usable"]}, photo-z matched {out["n_matched"]}, background {out["n_bg"]} (odds>={odds}, z>zl+{dz}), '
              f'in annulus {out["n_in_annulus"]}, n_gal={out["n_gal_per_arcmin2"]:.1f}/arcmin2 (good-area frac {frac:.2f}), calibrated={out["calibrated"]}')
        for R, a, b, e, n in zip(D.R_bin, gt, D.g_x, err, D.n_gal):
            print(f'  R={R:5.2f} Mpc  g_t={a:+.4f}  g_x={b:+.4f}  +/-{e:.4f}  N={n}')
        print(f'  S/N (1/R template)={A/sA:.1f}, quadrature={out["snr_quadrature"]:.1f}, cross chi2/dof={out["chi2_cross_per_dof"]:.2f} ({D.null_chi2:.1f}/{D.null_dof})')
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cluster'); ap.add_argument('--odds', type=float, default=0.8)
    ap.add_argument('--dz', type=float, default=0.15)
    ap.add_argument('--ls', action='store_true', help='Legacy Surveys photo-z background -> <cl>_gt_ls.json'); ap.add_argument('--noboost', action='store_true')
    ap.add_argument('--maglo', type=float, default=22.5); ap.add_argument('--maghi', type=float, default=26.0); ap.add_argument('--zs', type=float, default=0.9); ap.add_argument('--snr_min', type=float, default=None); ap.add_argument('--col', type=float, default=None, help='with --ls: add colour-selected (P_bg>col) LS-unmatched sources -> _gt_ls_col<thr>.json')
    a = ap.parse_args()
    main(a.cluster, a.odds, a.dz, maglo=a.maglo, maghi=a.maghi, zs_eff=a.zs, ls=a.ls, boost=not a.noboost, col=a.col, tag=('_ls' if a.ls else '') + (f'_col{a.col:g}' if a.col else '') + (f'_snr{a.snr_min:g}' if a.snr_min else ''), snr_min=a.snr_min)
