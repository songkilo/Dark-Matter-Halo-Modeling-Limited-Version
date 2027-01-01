"""Tests for scripts/xray/sb_profile_fit.py (no CIAO needed). Run: python tests/test_xray.py"""
import sys, tempfile, traceback
from pathlib import Path
import numpy as np
from scipy import integrate
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts' / 'xray'))
import sb_profile_fit as S
import run_cluster as RC
import spec_geom as G

RES = []


def check(name):
    def deco(fn):
        try:
            ok, msg = fn(); RES.append((name, ok, msg))
        except Exception:
            traceback.print_exc(); RES.append((name, False, 'exception'))
    return deco


@check('geom factor beta=2/3 -> pi/2')
def _():
    g = S.geom_factor(2 / 3); return abs(g - np.pi / 2) < 1e-12, f'{g:.6f}'


@check('geom factor vs numeric LOS integral (beta=0.8)')
def _():
    b = 0.8
    num = 2 * integrate.quad(lambda l: (1 + l * l) ** (-3 * b), 0, np.inf)[0]
    return abs(num / S.geom_factor(b) - 1) < 1e-6, f'{num:.6f} vs {S.geom_factor(b):.6f}'


@check('S0<->ne0 roundtrip and units (analytic recompute)')
def _():
    z, F1, rc, b, ne0 = 0.3, 0.02, 30.0, 2 / 3, 5e-3
    S0 = S.ne0_to_s0(ne0, rc, b, z, F1)
    back = float(S.s0_to_ne0(S0, rc, b, z, F1))
    # independent analytic: S0 = F1*1e-14/(4pi(1+z)^2) * Omega * ne0^2/1.2 * (pi/2) rc_cm
    rc_cm = rc * S.kpc_per_arcsec(z) * S.KPC_CM
    S0b = F1 * 1e-14 / (4 * np.pi * 1.3 ** 2) * S.ARCSEC ** 2 * ne0 ** 2 / 1.2 * (np.pi / 2) * rc_cm
    return abs(back / ne0 - 1) < 1e-10 and abs(S0 / S0b - 1) < 1e-10, f'rt {back/ne0:.12f} S0/S0b {S0/S0b:.12f}'


def simulate(tmp, seed=3, S0=6e-9, rc=12.0, beta=0.7, nx=900, pix=0.984, Eexp=4e7, bkg_pix=0.02, nps=25):
    from astropy.io import fits
    rng = np.random.default_rng(seed)
    d = Path(tmp); d.mkdir(parents=True, exist_ok=True)
    yy, xx = np.mgrid[0:nx, 0:nx]
    cx = cy = nx / 2 + 7.3
    r = np.hypot(xx - cx, yy - cy) * pix
    E = Eexp * (1 - 0.35 * np.hypot(xx - nx / 2, yy - nx / 2) / nx) * (1 + 0.1 * np.sin(xx / 150.))
    E[:, 440:446] = 0; E[:60, :] = 0                   # chip gap + edge
    om = pix ** 2
    mu_src = S0 * (1 + (r / rc) ** 2) ** (-3 * beta + .5) * E * om
    B = np.full_like(E, bkg_pix) * (E > 0)
    cnt = rng.poisson(mu_src + B).astype(float)
    regs = []
    for _ in range(nps):
        x, y = rng.uniform(50, nx - 50, 2)
        if np.hypot(x - cx, y - cy) * pix < 8: continue
        i, j = int(round(x)), int(round(y))
        n = rng.poisson(300)
        px = rng.normal(x, 0.8, n); py = rng.normal(y, 0.8, n)
        ok = (px > 0) & (px < nx - 1) & (py > 0) & (py < nx - 1)
        np.add.at(cnt, (py[ok].astype(int), px[ok].astype(int)), 1)
        regs.append(f'ellipse({x + 1:.2f},{y + 1:.2f},4.5,4.0,30)')   # physical = FITS pixel (1-based), LTM=1
    h = fits.Header()
    h['CTYPE1'] = 'RA---TAN'; h['CTYPE2'] = 'DEC--TAN'; h['CRPIX1'] = cx + 1; h['CRPIX2'] = cy + 1
    h['CRVAL1'] = 150.0; h['CRVAL2'] = 2.0; h['CDELT1'] = -pix / 3600; h['CDELT2'] = pix / 3600
    for n, a in (('0.5-2_thresh.img', cnt), ('0.5-2_thresh.expmap', E), ('bkg.img', B)):
        fits.writeto(d / n, a.astype(np.float32), h, overwrite=True)
    (d / 'ptsrc.reg').write_text('# Region file format: CIAO version 1.0\n' + '\n'.join(regs) + '\n')
    return d


@check('simulated beta-model: recover rc, beta, S0 within 3 sigma (PS masked, gap, exposure gradient)')
def _():
    S0t, rct, bt = 6e-9, 12.0, 0.7
    with tempfile.TemporaryDirectory() as t:
        d = simulate(Path(t) / '1', S0=S0t, rc=rct, beta=bt, Eexp=3e8, bkg_pix=0.05)
        o = S.load_obs_dir(d, centre_radec=(150.0, 2.0))
        assert o.psrc.sum() > 100
        c = S.find_centre([o], (150.0 + 5 / 3600, 2.0 - 4 / 3600), 'centroid', 30.0)
        off = np.hypot((c[0] - 150) * 3600, (c[1] - 2) * 3600)
        pix = S.build_pixels([o], c, 500.0)
        prof = S.build_profile(pix, 500.0, min_counts=40)
        f = S.fit_profile(prof, nsteps=1500, burn=600)
    out, ok = [], off < 3.0
    for k, tv in (('S0', S0t), ('rc_arcsec', rct), ('beta', bt)):
        m, e = S.summarize(f[k]); out.append(f'{k}={m:.3g}+-{e:.2g}(true {tv:.3g})'); ok &= abs(m - tv) < 3 * e
    return ok, f'centre off {off:.2f}", ' + ', '.join(out) + f', cash/dof={f["cash"]/f["dof"]:.2f}'


@check('core excision (rcut=15") still gives beta within 3 sigma')
def _():
    with tempfile.TemporaryDirectory() as t:
        d = simulate(Path(t) / '2', seed=5, rc=12.0, beta=0.7, Eexp=3e8)
        o = S.load_obs_dir(d, centre_radec=(150.0, 2.0))
        c = S.find_centre([o], (150.0, 2.0), 'centroid', 30.0)
        prof = S.build_profile(S.build_pixels([o], c, 500.0), 500.0, rcut=15.0, min_counts=40)
        f = S.fit_profile(prof, nsteps=1500, burn=600)
    m, e = S.summarize(f['beta'])
    return abs(m - 0.7) < 3 * e + 0.02, f'beta={m:.3f}+-{e:.3f}'


@check('T precedence: published > spectral(>=1000 cts) > assumed; cli wins')
def _():
    sp = dict(T=6.0, net_counts=5000.0); lo = dict(T=6.0, net_counts=300.0)
    nan = float('nan')
    a = RC.choose_T(8.0, 'lit', sp)               # published wins, our T only a comparison column
    b = RC.choose_T(nan, '', sp)                  # no_T cluster with good spectrum -> spectral
    c = RC.choose_T(nan, '', lo)                  # too few counts -> default + flags
    d = RC.choose_T(nan, '', None)
    e = RC.choose_T(8.0, 'lit', sp, cli_T=4.0)
    ok = (a[:2] == (8.0, 'published') and b[:2] == (6.0, 'spectral') and b[3] == []
          and c[:2] == (5.0, 'assumed_default') and 'T_spec_low_counts' in c[3] and 'T_assumed' in c[3]
          and d[:2] == (5.0, 'assumed_default') and 'T_spec_low_counts' not in d[3] and e[:2] == (4.0, 'cli'))
    return ok, f'{a[:2]} {b[:2]} {c[:2]} {e[:2]}'


@check('annulus radii: 70-500 kpc -> arcsec at z (Planck18), round trip')
def _():
    z = 0.3
    ri, ro = G.annulus_arcsec(z)
    k = S.kpc_per_arcsec(z)
    return abs(ri * k - 70) < 1e-6 and abs(ro * k - 500) < 1e-6 and 10 < ri < 20 and 100 < ro < 120, f'{ri:.2f}-{ro:.2f} arcsec'


@check('point-source exclusion keeps compact, drops extended and excluded regions')
def _():
    txt = chr(10).join(['ellipse(100,100,4,3,30)', 'ellipse(200,200,40,30,0)', '-circle(1,1,2)', 'circle(5,5,10)'])
    r = G.point_source_regions(txt)
    return len(r) == 2 and r[0].startswith('ellipse(100') and r[1].startswith('circle(5'), str(r)


if __name__ == '__main__':
    for n, ok, msg in RES:
        print(('PASS ' if ok else 'FAIL ') + n + ' | ' + msg)
    sys.exit(0 if all(r[1] for r in RES) else 1)
