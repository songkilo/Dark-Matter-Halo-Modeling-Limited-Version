"""Image-simulation calibration for one cluster:   python scripts/shapes/calibrate.py A209 [--train 24] [--val 16] [--jobs 8]
1. tune the simulation to the real coadd (FWHM from the stellar r_h, noise rms, noise-correlation kappa, usable density);
2. train m(S/N,size) on `train` fields (g0=0.05)          -> data/shapes/calib_<cl>.json  (applied by run_cluster merge)
3. validate on independent fields (after the table): m, c, alpha; g0=0.02/0.05/0.1; null tests (g=0 with the PSF pattern
   flipped / rotated by 90 deg)                           -> outputs/shapes/<cl>_calib_validation.json
Re-run `run_cluster.py <cl>` afterwards to apply the table."""
import argparse, json, pickle, sys, time
from dataclasses import asdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
import config
from astropy.io import fits
from shapes import sims, pipeline as pl, calib, clusters, run_cluster as RC


def _jsonable(o):
    if isinstance(o, dict): return {k: _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [_jsonable(v) for v in o]
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, np.ndarray): return o.tolist()
    return o


def data_stats(name):
    tab = fits.getdata(config.SHAPES_OUT / f'{name}_shapes.fits', memmap=False)
    u = tab['flags'] == 0
    q = lambda a: np.nanpercentile(a[u], [10, 25, 50, 75, 90]).tolist()
    summ = json.load(open(config.SHAPES_OUT / f'{name}_summary.json'))
    psf, kap = pickle.load(open(config.SHAPES_WORK / name / 'psf.pkl', 'rb'))
    return dict(snr=q(tab['snr']), size_ratio=q(tab['size_ratio']), mag=q(tab['mag']), **summ, kappa=np.asarray(kap[1]).tolist())


def tune(name, jobs, log=print):
    D = data_stats(name)
    cfg = sims.SimConfig(npix=2048, pixscale=D["pixscale"], zp=D["zp"], sigma_pix=D["rms_pix"], count_slope=0.30, mag_min=20.5)
    pp = pl.Params(zp=D['zp'], pixscale=D['pixscale'], psf_order=3)
    # 0. stellar magnitude range / density: the CLASH-tuned defaults (19-22.8 mag, 6/arcmin^2) leave too few S/N>60 stars in noisy
    #    (g-band, rms ~ 2.4 counts at zp 30) mosaics. If the data's PSF-star median mag is > 1 mag from the sim's, use the data's.
    import glob
    mg = [np.load(f)['mag'] for f in glob.glob(str(config.SHAPES_WORK / name / 'stars_*.npz')) if int(np.load(f)['n']) > 0]
    if mg:
        mg = np.concatenate(mg)
        if abs(np.median(mg) - 0.5 * (cfg.star_mag_min + cfg.star_mag_max)) > 1.0:
            cfg.star_mag_min, cfg.star_mag_max = float(np.percentile(mg, 1)), float(np.percentile(mg, 99)) + 0.3
            cfg.star_density = max(8.0, 3 * len(mg) / D["area_arcmin2"])
            log(f'  star mag range from data: {cfg.star_mag_min:.1f}-{cfg.star_mag_max:.1f}, density {cfg.star_density:.1f}/arcmin2')
    # 1. noise correlation
    best = None
    for sc in (0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8):
        c = sims.SimConfig(npix=1024, noise_corr_sigma=sc, sigma_pix=cfg.sigma_pix)
        f = sims.make_field(c, 5)
        im = sims.render(f, with_gals=False, with_stars=False)
        _, k = pl.noise_kappa(im - im.mean(), np.zeros(im.shape, np.int32), np.zeros(im.shape, bool), np.full(im.shape, cfg.sigma_pix))
        err = np.sum((np.log(k) - np.log(D['kappa'])) ** 2)
        log(f'  noise_corr_sigma={sc}: kappa={np.round(k,2)} (data {np.round(D["kappa"],2)})')
        if best is None or err < best[0]: best = (err, sc)
    cfg.noise_corr_sigma = best[1]
    # 2. FWHM from the stellar r_h (r_h ~ 0.6 FWHM; two refinements)
    cfg.fwhm = D['rh_star_px'] * D['pixscale'] / 0.6
    for it in range(2):
        r = pl.run_array(sims.render(sims.make_field(sims.SimConfig(**{**asdict(cfg), 'npix': 1024}), 3)),
                         pl.Params(zp=D['zp'], pixscale=D['pixscale'], psf_order=2, star_snr=60), log=lambda *a: None)
        rh = r['meta']['rh_star_px']
        log(f'  sim r_h*={rh:.3f}px vs data {D["rh_star_px"]:.3f} (fwhm {cfg.fwhm:.3f}")')
        cfg.fwhm *= D['rh_star_px'] / rh
    # 3. galaxy density: match usable (flags==0) per arcmin^2
    for it in range(3):
        r = pl.run_array(sims.render(sims.make_field(cfg, 11)), pp, log=lambda *a: None)
        c = r['cat']; u = c['flags'] == 0
        area = (cfg.npix * cfg.pixscale / 60) ** 2
        dens = u.sum() / area
        log(f'  gal_density={cfg.gal_density:.1f}: usable {dens:.1f}/arcmin2 (data {D["usable_per_arcmin2"]:.1f}); '
            f'detections {len(u)/area:.0f} (data {D["detections_per_arcmin2"]:.0f})')
        cfg.gal_density *= D['usable_per_arcmin2'] / dens
    sim_q = {k: np.nanpercentile(v[u], [10, 25, 50, 75, 90]).tolist() for k, v in
             (('snr', c['snr']), ('size_ratio', c['rh'] / r['meta']['rh_star_px']), ('mag', c['mag']))}
    return cfg, pp, D, sim_q


def main(name, ntrain=24, nval=16, jobs=8, g0=0.05):
    RC.setup_logging(name + '_calib')
    log = RC.log.info
    t0 = time.time()
    cfg, pp, D, sim_q = tune(name, jobs, log)
    log(f'tuned config: {asdict(cfg)}')
    log('data quantiles (10,25,50,75,90): ' + json.dumps({k: np.round(D[k], 2).tolist() for k in ('snr', 'size_ratio', 'mag')}))
    log('sim  quantiles (10,25,50,75,90): ' + json.dumps({k: np.round(v, 2).tolist() for k, v in sim_q.items()}))
    cache = config.SHAPES_WORK / name / 'calib_sims'
    # ---- train
    fields = calib.run_set(cfg, range(1, ntrain + 1), g0, pp, cache=cache, nj=jobs, log=log)
    T = calib.assemble(fields, g0, pp)
    tab = calib.table(T)
    raw = calib.summarize(T)
    log(f'train ({len(T["r1"])} matched objects): uncalibrated m = {raw["m"][0]:+.4f} +/- {raw["m"][1]:.4f}')
    Path(config.SHAPES_CALIB).mkdir(parents=True, exist_ok=True)
    json.dump(_jsonable(dict(cluster=name, table=tab, config=asdict(cfg), params=asdict(pp), train_seeds=[1, ntrain], g0=g0,
                             m_uncalibrated=raw['m'], n_train_objects=int(len(T['r1'])), made=time.strftime('%Y-%m-%d %H:%M'))),
              open(RC.calib_path(name), 'w'), indent=1)
    # ---- validation (independent seeds)
    V = {}
    seeds = range(1001, 1001 + nval)
    fv = calib.run_set(cfg, seeds, g0, pp, cache=cache, nj=jobs, log=log)
    Tv = calib.assemble(fv, g0, pp)
    V['g0.05'] = dict(raw=calib.summarize(Tv), calibrated=calib.summarize(Tv, tab), leakage=calib.leakage(Tv, tab), n_fields=nval)
    s = V['g0.05']['calibrated']
    log(f'validation g0=0.05 ({s["n_obj"]} objects): m = {s["m"][0]:+.4f} +/- {s["m"][1]:.4f}; c1,c2 = {s["c1"][0]:+.5f}+/-{s["c1"][1]:.5f}, '
        f'{s["c2"][0]:+.5f}+/-{s["c2"][1]:.5f}')
    for g in (0.02, 0.10):
        nf = max(nval // 2, 6)
        f2 = calib.run_set(cfg, range(2001, 2001 + nf), g, pp, cache=cache, nj=jobs, log=log)
        T2 = calib.assemble(f2, g, pp)
        V[f'g0.{g}'] = dict(raw=calib.summarize(T2), calibrated=calib.summarize(T2, tab), n_fields=nf)
        s = V[f'g0.{g}']['calibrated']
        log(f'validation g0={g} ({s["n_obj"]} objects): m = {s["m"][0]:+.4f} +/- {s["m"][1]:.4f}')
    # ---- PSF leakage with strong PSF anisotropy (amp 0.08) and null tests
    for tag, kw in (('psf_strong', dict(psf_ell_amp=0.08)), ('psf_strong_flipped', dict(psf_ell_amp=0.08, psf_ell_sign=-1.0)),
                    ('psf_strong_rot90', dict(psf_ell_amp=0.08, psf_rot90=True))):
        c2 = sims.SimConfig(**{**asdict(cfg), **kw})
        f3 = calib.run_set(c2, range(3001, 3001 + max(nval // 2, 6)), g0, pp, cache=cache / tag, nj=jobs, log=log)
        T3 = calib.assemble(f3, g0, pp)
        V[tag] = dict(calibrated=calib.summarize(T3, tab), leakage=calib.leakage(T3, tab))
        s, a = V[tag]['calibrated'], V[tag]['leakage']
        log(f'{tag}: c1={s["c1"][0]:+.5f}+/-{s["c1"][1]:.5f} c2={s["c2"][0]:+.5f}+/-{s["c2"][1]:.5f}  alpha={a["alpha"][0]:+.3f}+/-{a["alpha"][1]:.3f} '
            f'(uncorrected e: alpha_raw={a["alpha_raw"][0]:+.3f}+/-{a["alpha_raw"][1]:.3f})')
    # zero-shear null: g0 -> 0 (m irrelevant), mean g must be ~0 and independent of the PSF sign
    json.dump(_jsonable(dict(cluster=name, config=asdict(cfg), data_quantiles={k: D[k] for k in ('snr', 'size_ratio', 'mag')},
                             sim_quantiles=sim_q, validation=V, seconds=time.time() - t0)),
              open(config.SHAPES_OUT / f'{name}_calib_validation.json', 'w'), indent=1)
    log(f'done in {time.time()-t0:.0f}s')


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cluster'); ap.add_argument('--train', type=int, default=24)
    ap.add_argument('--val', type=int, default=16); ap.add_argument('--jobs', type=int, default=8); ap.add_argument('--g0', type=float, default=0.05)
    a = ap.parse_args()
    main(a.cluster, a.train, a.val, a.jobs, a.g0)
