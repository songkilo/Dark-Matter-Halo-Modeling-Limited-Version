"""Task-1 diagnostics: real HSC A1689 tile r0c1 vs the calibration sims (distributions, flags, neighbours, noise ACF).
   python scripts/shapes/hsc_diag.py   -> outputs/shapes/A1689_hsc_diag.json (summaries only)"""
import json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
import config
from scipy.spatial import cKDTree
from scipy import ndimage as ndi
from shapes import pipeline as pl

NAME = 'A1689_HSC_r0c1'
PIX = 0.168
W = config.SHAPES_WORK / NAME
MB = np.arange(20, 27.01, 1.0)


def data_cat():
    from shapes import run_cluster as RC
    S = RC.Setup(NAME)
    out = []
    for t in S.tiles:
        g = np.load(W / f'gal_{t["id"]:02d}.npz', allow_pickle=True)
        if int(g['n']) == 0:
            continue
        d = {k: g[k] for k in ('x', 'y', 'snr', 'Pg', 'f_other', 'flags', 'rh')}
        d['mag'] = -2.5 * np.log10(np.where(g['flux'] > 0, g['flux'], np.nan)) + 27.0
        d['area'] = (t['cx1'] - t['cx0']) * (t['cy1'] - t['cy0']) * PIX ** 2 / 3600.0
        out.append(d)
    A = sum(d['area'] for d in out)
    cat = {k: np.concatenate([d[k] for d in out]) for k in out[0] if k != 'area'}
    cat['rh_star'] = float(pl_rh_star())
    return cat, A


def pl_rh_star():
    return json.load(open(config.SHAPES_OUT / f'{NAME}_summary.json'))['rh_star_px']


def sim_cat(seeds=range(1001, 1017), cache=None):
    cache = cache or (W / 'calib_sims')
    out = []
    for s in seeds:
        r = np.load(cache / f'field_{s}_g0.05.npz', allow_pickle=True)['res'][0]
        out.append({k: np.asarray(r[k]) for k in ('x', 'y', 'snr', 'rh', 'mag', 'flags', 'Pg')} | dict(rh_star=float(r['rh_star'])))
    area = len(seeds) * (2048 * PIX / 60) ** 2
    cat = {k: np.concatenate([o[k] for o in out]) for k in ('snr', 'rh', 'mag', 'flags', 'Pg')}
    cat['rh_star'] = out[0]['rh_star']
    # neighbour distance computed per field
    nn = []
    for o in out:
        t = cKDTree(np.c_[o['x'], o['y']]); d, _ = t.query(np.c_[o['x'], o['y']], k=2); nn.append(d[:, 1])
    cat['nn'] = np.concatenate(nn) * PIX
    return cat, area


def data_nn():
    nn = []
    for i in range(16):
        t = np.load(W / f'tile_{i:02d}.npz')
        if bool(t['empty']):
            continue
        x, y = t['c_x'], t['c_y']
        d, _ = cKDTree(np.c_[x, y]).query(np.c_[x, y], k=2)
        h, w = t['sub'].shape
        ok = (x > 96) & (x < w - 96) & (y > 96) & (y < h - 96)
        nn.append(d[ok, 1] * PIX)
    return np.concatenate(nn)


def summ(c, area, has_f=False):
    u = c['flags'] == 0
    q = lambda a, m=u: np.nanpercentile(a[m], [10, 25, 50, 75, 90]).round(2).tolist()
    s = dict(det_per_arcmin2=len(c['flags']) / area, usable_per_arcmin2=int(u.sum()) / area,
             snr_q=q(c['snr']), size_q=q(c['rh'] / c['rh_star']), mag_q=q(c['mag']), Pg_q=q(c['Pg']))
    if has_f:
        s['f_other_q_usable'] = q(c['f_other'])
    # per-flag rates among detections
    s['flag_frac'] = {n: float(((c['flags'] & b) > 0).mean()) for n, b in pl.FLAGNAMES.items()}
    s['flag_frac_magbin'] = {}
    mag = c['mag']
    s['det_vs_mag'] = [float(((mag >= a) & (mag < b)).sum() / area) for a, b in zip(MB[:-1], MB[1:])]
    s['usable_vs_mag'] = [float(((mag >= a) & (mag < b) & u).sum() / area) for a, b in zip(MB[:-1], MB[1:])]
    sr = c['rh'] / c['rh_star']
    s['usable_vs_size'] = [float(((sr >= a) & (sr < b) & u).sum() / area) for a, b in zip((1.15, 1.4, 1.8, 2.5, 4.0), (1.4, 1.8, 2.5, 4.0, 99))]
    s['usable_vs_snr'] = [float(((c['snr'] >= a) & (c['snr'] < b) & u).sum() / area) for a, b in zip((10, 14, 20, 30, 50, 100), (14, 20, 30, 50, 100, 1e9))]
    s['pg_by_snr'] = [float(np.nanmedian(c['Pg'][u & (c['snr'] >= a) & (c['snr'] < b)])) for a, b in zip((10, 14, 20, 30, 50), (14, 20, 30, 50, 1e9))]
    return s


def acf2d(f, m, rmax=8):
    """Masked normalised 2D autocorrelation; returns (2rmax+1)^2 array centred at lag 0 (1 at centre)."""
    n = np.array(f.shape) * 2
    F = np.fft.rfft2(f * m, n); M = np.fft.rfft2(m.astype(float), n)
    num = np.fft.irfft2(np.abs(F) ** 2, n); den = np.fft.irfft2(np.abs(M) ** 2, n)
    a = num / np.maximum(den, 1)
    a = np.fft.fftshift(a)
    cy, cx = n[0] // 2, n[1] // 2
    a = a[cy - rmax:cy + rmax + 1, cx - rmax:cx + rmax + 1]
    return a / a[rmax, rmax]


def acf_data(rmax=8):
    acc = 0; k = 0
    for i in (0, 1, 2, 5, 6, 9, 10, 13):
        t = np.load(W / f'tile_{i:02d}.npz')
        if bool(t['empty']):
            continue
        sky = ~ndi.binary_dilation((t['seg'] > 0) | t['bad'], iterations=8)
        f = np.where(sky, t['sub'] / t['rms'], 0.0)
        f = f - f[sky].mean()
        acc = acc + acf2d(f, sky, rmax); k += 1
    return acc / k


def acf_sim(cfg_noise, rmax=8):
    from shapes import sims
    c = sims.SimConfig(npix=2048, noise_corr_sigma=cfg_noise, sigma_pix=1.0, sky=0.0)
    f = sims.render(sims.make_field(c, 5), with_gals=False, with_stars=False).astype(float)
    f -= f.mean()
    return acf2d(f, np.ones(f.shape, bool), rmax)


def acf_summary(a, rmax=8):
    ax = lambda a_, k: [float(a_[rmax, rmax + j]) for j in range(1, k)]
    yy, xx = np.mgrid[-rmax:rmax + 1, -rmax:rmax + 1]
    r = np.hypot(xx, yy)
    rad = [float(a[(r >= j - 0.5) & (r < j + 0.5)].mean()) for j in range(1, 7)]
    return dict(along_x=ax(a, 7), along_y=[float(a[rmax + j, rmax]) for j in range(1, 7)],
                diag=[float(a[rmax + j, rmax + j]) for j in range(1, 5)], radial_mean=rad,
                sum_abs_pm8=float(a.sum()))


def main():
    cd, Ad = data_cat()
    cs, As = sim_cat()
    out = dict(area_data=Ad, area_sim=As)
    out['data'] = summ(cd, Ad, has_f=True)
    out['sim'] = summ(cs, As)
    nd = data_nn()
    # neighbour distance of usable objects (sim) vs data (all detections; usable-mask not stored per object for data nn -> all dets)
    out['nn_all_det_q_arcsec'] = dict(data=np.percentile(nd, [10, 25, 50, 75]).round(2).tolist(), sim=np.percentile(cs['nn'], [10, 25, 50, 75]).round(2).tolist())
    ad = acf_data(); out['acf_data'] = acf_summary(ad)
    cfgs = json.load(open(ROOT / 'data' / 'shapes' / f'calib_{NAME}.json'))['config']
    out['acf_sim_gauss%.1f' % cfgs['noise_corr_sigma']] = acf_summary(acf_sim(cfgs['noise_corr_sigma']))
    np.save(W / 'acf_data.npy', ad)
    json.dump(out, open(config.SHAPES_OUT / 'A1689_hsc_diag.json', 'w'), indent=1)
    for k in ('data', 'sim'):
        s = out[k]
        print(k, {a: (np.round(b, 3).tolist() if not isinstance(b, dict) else {x: round(y, 3) for x, y in b.items()}) for a, b in s.items()})
    print('nn', out['nn_all_det_q_arcsec'])
    print('acf data', {k: np.round(v, 3).tolist() for k, v in out['acf_data'].items()})
    print('acf sim ', {k: np.round(v, 3).tolist() for k, v in out['acf_sim_gauss0.4'].items()})


if __name__ == '__main__':
    main()
