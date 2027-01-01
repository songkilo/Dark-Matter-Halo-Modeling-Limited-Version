"""Driver: reduced Chandra products -> gas beta-model parameters for one cluster (or --all / --validate).

  python run_cluster.py "Abell 1758"                    # fits full profile and core-excised (r>--rcut-kpc), appends outputs/xray/gas_fits.csv
  python run_cluster.py --all --prio 1                  # every prio-1 cluster that has reduced products
  python run_cluster.py --validate                      # prio-2 clusters: compare with data/gas_beta_params.csv (status=verified)
  python run_cluster.py --list-coords                   # print cluster,ra,dec to paste into the HEASARC nH tool (HI4PI)
Options: --centre {centroid,peak,lens}  --lens-radec RA,DEC  --rmax-kpc 1000  --rcut-kpc 50  --nsteps 2500  --T keV --nh 1e22
Never writes data/gas_beta_params.csv. Temperatures / nH come from data/xray/cluster_T_nH.csv (columns
cluster,T_keV,T_source,nH_1e22,nH_source). T precedence (choose_T): --T > published T_keV (T_source='published') > our spectral T from
outputs/xray/T_fits.csv (fit_T.py; net counts >= 1000; T_source='spectral') > 5 keV flagged T_assumed. T_pub / T_spec* columns are always
filled when available, so published-vs-ours can be compared. nH missing -> 0.03 (flag nH_assumed).
"""
import argparse, os, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent.parent))
import config
import sb_profile_fit as S

OBS_LIST = config.CHANDRA_RAW / 'obsid_list_trim.csv'
OUT = config.XRAY_OUT / 'gas_fits.csv'
COLS = ['name', 'z', 'n_obsid', 'exp_ks', 'net_counts', 'rmax_kpc', 'n_e0', 'n_e0_err', 'rc_kpc', 'rc_kpc_err', 'beta', 'beta_err',
        'T_keV_used', 'T_source', 'T_ref', 'T_pub', 'T_spec', 'T_spec_lo', 'T_spec_hi', 'T_spec_counts', 'nH_1e22', 'core_excised', 'ne0_frac_T_lo', 'ne0_frac_T_hi', 'cash_per_dof', 'centre_ra', 'centre_dec', 'flags']
COLS2 = ['name', 'z', 'n_obsid', 'exp_ks', 'net_counts', 'rmax_kpc', 'model', 'ne01', 'ne01_err', 'rc1_kpc', 'rc1_err', 'ne02', 'ne02_err', 'rc2_kpc', 'rc2_err', 'beta', 'beta_err',
         'mgas_1Mpc_Msun', 'mgas_1Mpc_err', 'T_keV_used', 'T_source', 'nH_1e22', 'core_excised', 'cash_per_dof', 'centre_ra', 'centre_dec', 'flags']
T_DEFAULT, NH_DEFAULT = 5.0, 0.03
MIN_SPEC_COUNTS = 1000.0
T_FITS = config.XRAY_OUT / 'T_fits.csv'


def choose_T(pub_T, pub_ref, spec, cli_T=None, min_counts=MIN_SPEC_COUNTS, default=T_DEFAULT):
    """T precedence -> (T, T_source, T_ref, flags). pub_T: published T (keV) or NaN/None; spec: dict(T, net_counts) from T_fits.csv or None.
    cli > published (ACCEPT/literature) > our spectral T (net counts >= min_counts) > assumed default (flagged).
    When both published and our T exist the caller records both (comparison columns), only the published one is used."""
    flags = []
    have_pub = pub_T is not None and np.isfinite(pub_T)
    spec_ok = spec is not None and np.isfinite(spec['T']) and spec['net_counts'] >= min_counts
    if cli_T:
        return float(cli_T), 'cli', 'cli', flags
    if have_pub:
        return float(pub_T), 'published', pub_ref, flags
    if spec_ok:
        return float(spec['T']), 'spectral', 'this work: Chandra annulus fit (T_fits.csv)', flags
    if spec is not None:
        flags.append('T_spec_low_counts')
    flags.append('T_assumed')
    return default, 'assumed_default', 'assumed_default', flags


def load_T_fits():
    if not T_FITS.exists():
        return pd.DataFrame(columns=['cluster', 'T', 'T_lo', 'T_hi', 'Z', 'nH', 'cstat_dof', 'net_counts', 'aperture_kpc', 'n_obsid'])
    d = pd.read_csv(T_FITS); d['key'] = d['cluster'].map(config._norm)
    return d


XMM_RED = Path(os.environ.get('XMM_RED', '/tmp/xmm_red'))


def xmm_aeff(arf, kT, z, nh22):
    """Band (0.5-2 keV) mean on-axis pn effective area [cm^2] weighted by an absorbed thermal-bremsstrahlung photon spectrum
    dN/dE ~ E^-1 exp(-(1+z)E/kT) exp(-nH sigma(E)), sigma ~ 2.4e-22 E^-8/3 cm^2 (few-% approximation to apec; RMF ignored)."""
    from astropy.io import fits
    h = fits.getdata(arf, 'SPECRESP'); E = 0.5 * (h['ENERG_LO'] + h['ENERG_HI']); A = h['SPECRESP']
    m = (E >= 0.5) & (E <= 2.0)
    w = np.exp(-(1 + z) * E[m] / kT - nh22 * 1e22 * 2.4e-22 * E[m] ** (-8 / 3)) / E[m]
    return float(np.sum(w * A[m]) / np.sum(w))


def slug(n):
    import re
    return re.sub(r'[^A-Za-z0-9.+-]+', '_', n)


def load_tables():
    ol = pd.read_csv(OBS_LIST)
    g = pd.read_csv(config.DATA_DIR / 'gas_beta_params.csv')
    g['key'] = g['name'].map(config._norm)
    cov = pd.read_csv(config.DATA_DIR / 'xray_archive_coverage.csv')
    cov['key'] = cov['name'].map(config._norm)
    tn = config.DATA_DIR / 'xray' / 'cluster_T_nH.csv'
    tn = pd.read_csv(tn) if tn.exists() else pd.DataFrame(columns=['cluster', 'T_keV', 'T_source', 'nH_1e22', 'nH_source'])
    tn['key'] = tn['cluster'].map(config._norm)
    return ol, g, cov, tn


def fit_cluster(name, ol, g, cov, tn, a):
    flags = []
    sl = slug(name); key = config._norm(name)
    rows = g[g.key == key]
    if not len(rows):
        raise KeyError(f'{name}: not in gas_beta_params.csv (need redshift)')
    z = float(rows.iloc[0]['z'])
    if a.xmm:   # EPIC-pn products of xmm_reduce.sh (exposure in s, vignetted); converted to cm^2 s count/photon below
        ox = pd.read_csv(config.DATA_DIR / 'xray' / 'xmm_obsids.csv', dtype={'obsid': str})
        obs_ids = ox[(ox.cluster == name) & ox.instrument_mode.str.contains('EPIC-pn')].obsid.tolist()
        dirs = [XMM_RED / sl / str(o) for o in obs_ids]; flags.append('XMM_pn_bkg=free_constant')
    else:
        obs_ids = ol[(ol.cluster == name) & (ol.grating == 'NONE')].obsid.tolist()
        dirs = [config.CHANDRA_RED / sl / str(o) for o in obs_ids]
    dirs = [d for d in dirs if (d / 'DONE').exists()]
    if not dirs:
        raise FileNotFoundError(f'{name}: no reduced obsids in {config.CHANDRA_RED / sl} (run ciao_reduce.sh)')
    if len(dirs) < len(obs_ids):
        flags.append(f'only_{len(dirs)}_of_{len(obs_ids)}_obsids')
    # start position
    c = cov[cov.key == key]
    if len(c):
        start = (float(c.iloc[0]['ra']), float(c.iloc[0]['dec'])); flags.append('start=coverage_csv') if False else None
    else:
        m = S.load_obs_dir(dirs[0]).meta
        start = (float(m['RA_TARG']), float(m['DEC_TARG']))
    kpa = S.kpc_per_arcsec(z)
    mode = a.centre
    obs = []
    for d in list(dirs):
        try:
            obs.append(S.load_obs_dir(d, centre_radec=start, **(dict(ps_max_arcsec=100.0, ps_core_arcsec=30.0) if a.xmm else {})))
        except (TypeError, ValueError, OSError) as e:      # truncated/corrupt local product: drop this obsid, flag it
            dirs.remove(d); flags.append(f'obsid_{d.name}_unreadable'); print(f'  [drop] {d}: {e}')
    if mode == 'lens':
        centre = tuple(float(v) for v in a.lens_radec.split(','))
    else:
        centre = S.find_centre(obs, start, 'centroid' if mode == 'centroid' else 'peak', radius_arcsec=100.0 / kpa)
    sep = np.hypot((centre[0] - start[0]) * np.cos(np.deg2rad(start[1])), centre[1] - start[1]) * 3600 * kpa
    if sep > 200:
        flags.append(f'centre_{sep:.0f}kpc_from_start')
    # T and nH
    t = tn[tn.key == key]
    pubT = float(t.iloc[0]['T_keV']) if len(t) and np.isfinite(t.iloc[0]['T_keV']) else np.nan
    pubref = str(t.iloc[0]['T_source']) if len(t) else ''
    tf = load_T_fits()
    sp = tf[tf.key == key] if len(tf) else []
    spec = sp.iloc[0].to_dict() if len(sp) else None
    T, Tsrc, Tref, tflags = choose_T(pubT, pubref, spec, a.T)
    flags += tflags
    nh = float(t.iloc[0]['nH_1e22']) if len(t) and np.isfinite(t.iloc[0]['nH_1e22']) else NH_DEFAULT
    if a.nh: nh = a.nh
    if not (len(t) and np.isfinite(t.iloc[0]['nH_1e22'])): flags.append('nH_assumed')
    if a.xmm:
        for o, d in zip(obs, dirs): o.exp = o.exp * xmm_aeff(d / 'onaxis.arf', T, z, nh)
    else:   # Chandra expmap is monochromatic (1.5 keV): scale to spectrum-weighted band area (ARF ratio ~0.5-0.7; fixes ne0 low by sqrt)
        from astropy.io import fits as _f
        rat = []
        for d in dirs:
            arf = d / 'spec' / 'src.arf'
            if arf.exists():
                h = _f.getdata(arf, 'SPECRESP'); a15 = float(np.interp(1.5, 0.5 * (h['ENERG_LO'] + h['ENERG_HI']), h['SPECRESP']))
                rat.append(xmm_aeff(arf, T, z, nh) / a15)
            else:
                rat.append(np.nan)
        if np.isfinite(rat).any():
            if not np.isfinite(rat).all():
                flags.append('arf_ratio_filled_with_mean')
            for o, r in zip(obs, np.where(np.isfinite(rat), rat, np.nanmean(rat))): o.exp = o.exp * r
        else:
            flags.append('no_arf_band_correction')
    F1, esrc = S.emissivity_lookup(name, z, T, nh)
    if F1 is None:
        flags.append('no_emissivity(ne0=NaN)')
    F1lo = S.emissivity_lookup(name, z, T * 0.6, nh)[0] if F1 else None
    F1hi = S.emissivity_lookup(name, z, T * 1.6, nh)[0] if F1 else None
    rmax_as = min(a.rmax_kpc / kpa, 900.0)
    out = []
    for rcut_kpc in (0.0, a.rcut_kpc):
        fl = list(flags)
        pix = S.build_pixels(obs, centre, rmax_as)
        try:
            prof = S.build_profile(pix, rmax_as, rcut=rcut_kpc / kpa, min_counts=a.min_counts)
        except ValueError as e:
            fl.append(str(e)); out.append(dict(name=name, z=z, core_excised=rcut_kpc, flags=';'.join(fl))); continue
        if a.twobeta:
            import sb_2beta as S2
            f2 = S2.fit_profile2(prof, nsteps=a.nsteps, burn=a.nsteps // 2); ch = f2['chain']
            sub = ch[np.random.default_rng(0).choice(len(ch), min(400, len(ch)), replace=False)]
            kk = [S.s0_to_ne0(np.exp(sub[:, i]), np.exp(sub[:, j]), sub[:, 4], z, F1) if F1 else np.full(len(sub), np.nan) for i, j in ((0, 1), (2, 3))]
            rk = [np.exp(sub[:, 1]) * kpa, np.exp(sub[:, 3]) * kpa]
            mg = S2.mgas_mpc(kk[0], rk[0], kk[1], rk[1], sub[:, 4])
            q = lambda v: S.summarize(v)
            fl2 = list(fl)
            if np.isfinite(f2['tau']) and f2['tau'] > a.nsteps / 30: fl2.append(f'emcee_short_tau{f2["tau"]:.0f}')
            if f2['cash'] / f2['dof'] > 1.5: fl2.append('poor_fit(2beta)')
            (n1, n1e), (r1, r1e), (n2, n2e), (r2, r2e), (bm, be), (mgm, mge) = q(kk[0]), q(rk[0]), q(kk[1]), q(rk[1]), q(sub[:, 4]), q(mg)
            if bm > 1.5 or (bm - be) < 0.31: fl2.append('beta_at_prior_edge')
            out.append(dict(name=name, z=z, n_obsid=len(dirs), exp_ks=sum(float(o.meta.get('LIVETIME', 0)) for o in obs) / 1e3,
                            net_counts=float(np.sum(prof.C - prof.B)), rmax_kpc=prof.edges[-1] * kpa, model='2beta_shared_beta',
                            ne01=n1, ne01_err=n1e, rc1_kpc=r1, rc1_err=r1e, ne02=n2, ne02_err=n2e, rc2_kpc=r2, rc2_err=r2e, beta=bm, beta_err=be,
                            mgas_1Mpc_Msun=mgm, mgas_1Mpc_err=mge, T_keV_used=T, T_source=Tsrc, nH_1e22=nh, core_excised=rcut_kpc,
                            cash_per_dof=f2['cash'] / f2['dof'], centre_ra=centre[0], centre_dec=centre[1], flags=';'.join(fl2)))
            print(f"  {name} 2beta rcut={rcut_kpc:.0f}: ne01={n1:.3g} rc1={r1:.0f} ne02={n2:.3g} rc2={r2:.0f} b={bm:.3f}+-{be:.3f} Mgas1Mpc={mgm:.3g}+-{mge:.2g} cash/dof={f2['cash']/f2['dof']:.2f} {';'.join(fl2)}")
            continue
        f = S.fit_profile(prof, nsteps=a.nsteps, burn=a.nsteps // 3)
        rc_k = f['rc_arcsec'] * kpa
        ne = S.s0_to_ne0(f['S0'], f['rc_arcsec'], f['beta'], z, F1) if F1 else np.full_like(rc_k, np.nan)
        (nem, nee), (rm, re_), (bm, be) = S.summarize(ne), S.summarize(rc_k), S.summarize(f['beta'])
        # T sensitivity: n_e0 scales as F1^-1/2
        thi = (F1 / F1lo) ** 0.5 if F1 and F1lo else np.nan   # T lower by 0.6 -> factor on ne0
        tlo = (F1 / F1hi) ** 0.5 if F1 and F1hi else np.nan
        if rcut_kpc and not (rm > 0): fl.append('rc_unconstrained')
        if np.isfinite(f['tau']) and f['tau'] > a.nsteps / 30: fl.append(f'emcee_short_tau{f["tau"]:.0f}')
        if rm / kpa < 2.0: fl.append('rc<2arcsec(unresolved_core)')
        if bm > 1.5 or (bm - be) < 0.31: fl.append('beta_at_prior_edge')
        if f['cash'] / f['dof'] > 1.5: fl.append('poor_fit(cool_core_or_merger?)')
        if rcut_kpc == 0 and rm < 60: fl.append('likely_cool_core_beta_inadequate')
        net = float(np.sum(prof.C - prof.B))
        exp_s = sum(float(o.meta.get('LIVETIME', 0)) for o in obs)
        out.append(dict(name=name, z=z, n_obsid=len(dirs), exp_ks=exp_s / 1e3, net_counts=net, rmax_kpc=prof.edges[-1] * kpa,
                        n_e0=nem, n_e0_err=nee, rc_kpc=rm, rc_kpc_err=re_, beta=bm, beta_err=be, T_keV_used=T, T_source=Tsrc, T_ref=Tref, T_pub=pubT,
                        T_spec=spec['T'] if spec else np.nan, T_spec_lo=spec['T_lo'] if spec else np.nan,
                        T_spec_hi=spec['T_hi'] if spec else np.nan, T_spec_counts=spec['net_counts'] if spec else np.nan,
                        nH_1e22=nh, core_excised=rcut_kpc, ne0_frac_T_lo=tlo, ne0_frac_T_hi=thi, cash_per_dof=f['cash'] / f['dof'],
                        centre_ra=centre[0], centre_dec=centre[1], flags=';'.join(fl)))
        print(f"  {name} rcut={rcut_kpc:.0f}kpc: ne0={nem:.3g}+-{nee:.2g} rc={rm:.1f}+-{re_:.1f} kpc beta={bm:.3f}+-{be:.3f} "
              f"net={net:.0f} rmax={prof.edges[-1]*kpa:.0f}kpc flags={';'.join(fl)}")
    return out


def upsert(rows, OUT=OUT):
    OUT.parent.mkdir(parents=True, exist_ok=True)
    new = pd.DataFrame(rows)
    new = new.reindex(columns=COLS2) if 'model' in new else new.reindex(columns=COLS)
    if OUT.exists():
        old = pd.read_csv(OUT)
        k = set(zip(new.name, new.core_excised))
        old = old[[(n, c) not in k for n, c in zip(old.name, old.core_excised)]]
        new = pd.concat([old, new], ignore_index=True)
    new.to_csv(OUT, index=False)


def validate(ol, g, cov, tn, a):
    ver = g[(g.status == 'verified')]
    names = [n for n in ol[ol.prio == 2].cluster.unique() if config._norm(n) in set(ver.key)]
    res = []
    for n in names:
        p = ver[ver.key == config._norm(n)].iloc[0]
        try:
            rows = fit_cluster(n, ol, g, cov, tn, a)
        except Exception as e:
            print(f'[skip] {n}: {e}'); continue
        upsert(rows)
        for r in rows:
            if 'n_e0' not in r: continue
            res.append(dict(name=n, core_excised=r['core_excised'], ne0_ratio=r['n_e0'] / p.n_e0_cm3 if p.n_e0_cm3 else np.nan,
                            rc_ratio=r['rc_kpc'] / p.rc_kpc_planck18, beta_ratio=r['beta'] / p.beta, beta_ours=r['beta'], beta_pub=p.beta,
                            rc_ours=r['rc_kpc'], rc_pub=p.rc_kpc_planck18, ne0_ours=r['n_e0'], ne0_pub=p.n_e0_cm3, flags=r['flags'],
                            pub_ref=p.reference, pub_model=p.model))
    df = pd.DataFrame(res)
    f = config.XRAY_OUT / 'validation.csv'; f.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(f, index=False)
    if len(df):
        pd.set_option('display.width', 200)
        print(df[['name', 'core_excised', 'ne0_ratio', 'rc_ratio', 'beta_ratio']].round(3).to_string(index=False))
        print('median ratios (full profile):', df[df.core_excised == 0][['ne0_ratio', 'rc_ratio', 'beta_ratio']].median().round(3).to_dict())
    print('wrote', f, '(published values are not same-model/same-cosmology in every case: see data/gas_beta_params_README.md)')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cluster', nargs='?'); ap.add_argument('--all', action='store_true'); ap.add_argument('--prio', type=int, default=1)
    ap.add_argument('--validate', action='store_true'); ap.add_argument('--list-coords', action='store_true')
    ap.add_argument('--centre', choices=['centroid', 'peak', 'lens'], default='centroid'); ap.add_argument('--lens-radec')
    ap.add_argument('--rmax-kpc', type=float, default=1000.0); ap.add_argument('--rcut-kpc', type=float, default=50.0)
    ap.add_argument('--nsteps', type=int, default=2500); ap.add_argument('--min-counts', type=float, default=30)
    ap.add_argument('--twobeta', action='store_true', help='shared-beta double-beta fit (sb_2beta.py); use with --out');ap.add_argument('--T', type=float); ap.add_argument('--nh', type=float); ap.add_argument('--out', help='output csv (default outputs/xray/gas_fits.csv; use for XMM validation on Chandra clusters)'); ap.add_argument('--xmm', action='store_true', help='use XMM pn products (xmm_reduce.sh)')
    a = ap.parse_args()
    warnings.filterwarnings('ignore')
    ol, g, cov, tn = load_tables()
    if a.list_coords:
        c = cov[['name', 'ra', 'dec']]
        print(c.to_csv(index=False)); return
    if a.validate:
        return validate(ol, g, cov, tn, a)
    names = sorted(ol[ol.prio == a.prio].cluster.unique()) if a.all else [a.cluster]
    for n in names:
        try:
            upsert(fit_cluster(n, ol, g, cov, tn, a), Path(a.out) if a.out else OUT)
        except Exception as e:
            print(f'[skip] {n}: {e}')


if __name__ == '__main__':
    main()
