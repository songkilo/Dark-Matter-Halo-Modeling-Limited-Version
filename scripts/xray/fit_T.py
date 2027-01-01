"""Joint Sherpa fit of the annulus spectra from spec_T.sh: T (and Z) per cluster -> outputs/xray/T_fits.csv.  Run in the CIAO python.

  python scripts/xray/fit_T.py "Abell 1758"      # one cluster
  python scripts/xray/fit_T.py --all             # every cluster with at least one SPEC_DONE obsid

Model per obsid: xsphabs * xsapec, nH fixed at the HI4PI value in data/xray/cluster_T_nH.csv (column nH_1e22; cluster is skipped if
missing -- no assumed nH), redshift fixed (gas_beta_params.csv / coverage csv), abundance table angr, cross-sections vern (same as
emissivity.py). kT and Z are shared by all obsids (Z free in 0.1-1, start 0.3); each obsid has its own APEC norm (different chip coverage
of the annulus). Fit: wstat (source + blank-sky background spectra, 'background' treated as Poisson) on counts grouped >=1 count,
0.5-7 keV, levmar then conf (1 sigma, 68%) for kT. Output columns: cluster,T,T_lo,T_hi,Z,nH,cstat_dof,net_counts,aperture_kpc,n_obsid
(T_lo/T_hi are the lower/upper 1-sigma errors, i.e. T-T_lo .. T+T_hi, both >=0; NaN if conf did not converge; cstat_dof = wstat/dof).
"""
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent.parent))
import config
import spec_geom as G

OUT = config.XRAY_OUT / 'T_fits.csv'
COLS = ['cluster', 'T', 'T_lo', 'T_hi', 'Z', 'nH', 'cstat_dof', 'net_counts', 'aperture_kpc', 'n_obsid']
EMIN, EMAX = 0.5, 7.0


def slug(n):
    import re
    return re.sub(r'[^A-Za-z0-9.+-]+', '_', n)


def spec_dirs(name):
    base = config.CHANDRA_RED / slug(name)
    return sorted(d / 'spec' for d in base.glob('*') if (d / 'spec' / 'SPEC_DONE').exists())


def nh_of(name):
    f = config.DATA_DIR / 'xray' / 'cluster_T_nH.csv'
    t = pd.read_csv(f)
    t = t[t.cluster.map(config._norm) == config._norm(name)]
    if not len(t) or not np.isfinite(t.iloc[0]['nH_1e22']):
        raise ValueError(f'{name}: no HI4PI nH in cluster_T_nH.csv (not assuming one)')
    return float(t.iloc[0]['nH_1e22'])


def fit_cluster(name, rin_kpc=G.RIN_KPC, rout_kpc=G.ROUT_KPC):
    import sherpa.astro.ui as ui
    from sherpa.astro import xspec
    dirs = spec_dirs(name)
    if not dirs:
        raise FileNotFoundError(f'{name}: no SPEC_DONE spectra under {config.CHANDRA_RED / slug(name)} (run spec_T.sh)')
    nh = nh_of(name)
    _, _, z = G.lookup(name)
    xspec.set_xsabund('angr'); xspec.set_xsxsect('vern')
    ui.clean(); ui.set_stat('wstat'); ui.set_method('levmar')
    ids = list(range(1, len(dirs) + 1))
    for i, d in zip(ids, dirs):
        ui.load_pha(i, str(d / 'src.pi'))              # picks up ARF/RMF and background from the header keywords
        ui.group_counts(i, 1)
        ui.set_analysis(i, 'energy')
        ui.notice_id(i, EMIN, EMAX)
        if i == 1:
            ab = ui.create_model_component('xsphabs', 'ab'); ab.nH = nh; ui.freeze(ab)
        ap = ui.create_model_component('xsapec', f'ap{i}')
        ap.redshift = z; ui.freeze(ap.redshift)
        ap.kT.min, ap.kT.max = 0.3, 20.0; ap.Abundanc.min, ap.Abundanc.max = 0.1, 1.0
        if i == 1:
            ap.kT = 5.0; ap.Abundanc = 0.3; ap.norm = 1e-3
        else:
            ap1 = ui.get_model_component('ap1'); ap.kT = ap1.kT; ap.Abundanc = ap1.Abundanc; ap.norm = 1e-3
        ui.set_source(i, ab * ap)
    ui.fit()
    fr = ui.get_fit_results()
    ap1 = ui.get_model_component('ap1')
    T, Z = float(ap1.kT.val), float(ap1.Abundanc.val)
    try:
        ui.conf(ap1.kT)
        cr = ui.get_conf_results()
        lo, hi = cr.parmins[0], cr.parmaxes[0]
        T_lo = -float(lo) if lo is not None else np.nan
        T_hi = float(hi) if hi is not None else np.nan
    except Exception as e:                       # noqa
        print(f'  [warn] conf failed for {name}: {e}'); T_lo = T_hi = np.nan
    net = 0.0
    for i in ids:
        src = ui.calc_data_sum(EMIN, EMAX, id=i)
        bkg = ui.calc_data_sum(EMIN, EMAX, id=i, bkg_id=1)
        net += float(src) - float(ui.get_bkg_scale(i, 1)) * float(bkg)
    row = dict(cluster=name, T=T, T_lo=T_lo, T_hi=T_hi, Z=Z, nH=nh, cstat_dof=float(fr.statval) / float(fr.dof),
               net_counts=net, aperture_kpc=f'{rin_kpc:g}-{rout_kpc:g}', n_obsid=len(dirs))
    print(f"  {name}: kT={T:.2f} -{T_lo:.2f} +{T_hi:.2f} keV Z={Z:.2f} wstat/dof={row['cstat_dof']:.2f} net={net:.0f} n_obsid={len(dirs)}")
    return row


def upsert(row):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame([row]).reindex(columns=COLS)
    if OUT.exists():
        old = pd.read_csv(OUT)
        new = pd.concat([old[old.cluster != row['cluster']], new], ignore_index=True)
    new.to_csv(OUT, index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cluster', nargs='?'); ap.add_argument('--all', action='store_true')
    a = ap.parse_args()
    if a.all:
        slugs = sorted({d.parent.parent.name for d in config.CHANDRA_RED.glob('*/*/spec/SPEC_DONE')})
        ol = pd.read_csv(config.CHANDRA_RAW / 'obsid_list_trim.csv')
        names = [c for c in ol.cluster.unique() if slug(c) in set(slugs)]    # slug dirs -> names via the obsid list
    elif a.cluster:
        names = [a.cluster]
    else:
        ap.error('give a cluster or --all')
    for n in names:
        try:
            upsert(fit_cluster(n))
        except Exception as e:
            print(f'[skip] {n}: {e}')


if __name__ == '__main__':
    main()
