"""KiDS-1000 e2 sign test on several massive clusters (4 sign options, signed tangential S/N + cross chi2).
Extracts cutouts from the full SOM-gold catalogue (memmap, ~30 s) into DM_external/kids1000/cutouts_sign/, then
runs shear_cat 'kids1000' adapter (which negates raw e2 internally) with flip_e1/flip_e2 options.
usage: python -P scripts/kids_sign_test.py"""
import sys, json, itertools
from pathlib import Path
import numpy as np
from astropy.table import Table
sys.path.insert(0, str(Path(__file__).resolve().parent.parent)); sys.path.insert(0, str(Path(__file__).resolve().parent))
import config, shear_cat as SC, shear_des_kids as K
import astropy.units as u
KD = config.DM_EXT / 'kids1000'; RAW = KD / 'raw'; OUT = KD / 'cutouts_sign'; OUT.mkdir(exist_ok=True)
# name, ra, dec, z  (NED/literature approx)
CL = [('Abell2744', 3.5835, -30.3883, 0.308), ('Abell1835', 210.2587, 2.8786, 0.2528), ('Abell1650', 194.6733, -1.7617, 0.0845),
      ('Abell1651', 194.8417, -4.1961, 0.0860), ('Abell2811', 10.5375, -28.5333, 0.108), ('Abell2667', 357.9142, -26.0842, 0.2264),
      ('Abell1750', 202.7083, -1.8667, 0.0855), ('Abell1773', 221.4750, 2.2400, 0.0770)]
L = json.load(open(RAW / 'kids_layout.json')); OFF = json.load(open(RAW / 'kids_offsets.json'))
KEEP = ['SeqNr', 'ALPHA_J2000', 'DELTA_J2000', 'Z_B', 'Z_B_MIN', 'Z_B_MAX', 'ODDS', 'MAG_AUTO', 'MASK', 'SG_FLAG', 'fitclass',
        'THELI_NAME', 'e1', 'e2', 'weight', '2D_measurement_variance', 'pixel_SNratio']
FMT = {'D': '>f8', 'E': '>f4', 'J': '>i4', 'I': '>i2', 'A': 'S'}

def extract():
    names, fmts, offs = [], [], []
    for k in KEEP:
        o, t, c = OFF[k]; names.append(k); offs.append(o); fmts.append(f'S{c}' if t == 'A' else FMT[t])
    dt = np.dtype({'names': names, 'formats': fmts, 'offsets': offs, 'itemsize': L['naxis1']})
    N = L['naxis2']; mm = np.memmap(RAW / 'KiDS_DR4.1_SOM_gold_WL_cat.fits', dtype=dt, mode='r', offset=L['data_start'], shape=(N,))
    cl = {}
    for n, ra, de, z in CL:
        Dl = config.COSMO.angular_diameter_distance(z).to(u.Mpc).value
        cl[n] = dict(ra=ra, dec=de, z=z, rad=min(np.degrees(4.0 / Dl), 1.0), parts=[])
    for a in range(0, N, 1_000_000):
        c = np.array(mm[a:a + 1_000_000]); r, d, w = c['ALPHA_J2000'].astype(float), c['DELTA_J2000'].astype(float), c['weight'].astype(float)
        ok = np.isfinite(r) & (w > 0)
        for n, q in cl.items():
            dx = ((r - q['ra'] + 180) % 360 - 180) * np.cos(np.radians(q['dec'])); s = ok & (np.hypot(dx, d - q['dec']) <= q['rad'])
            if s.any(): q['parts'].append(c[s])
    for n, q in cl.items():
        if not q['parts']: continue
        c = np.concatenate(q['parts']); t = Table()
        for k in KEEP:
            v = c[k]; t[k] = np.char.strip(v.astype(str)) if v.dtype.kind == 'S' else v.astype(v.dtype.newbyteorder('='))
        t.meta.update(Z_L=q['z'], RA0=q['ra'], DEC0=q['dec']); t.write(OUT / f'{n}.fits', overwrite=True)

if __name__ == '__main__':
    if not (OUT / 'Abell2744.fits').exists(): extract()
    print('options: (flip_e1,flip_e2) on top of adapter; adapter already negates RAW e2, so 01 == raw e2 sign flipped TWICE (=raw), 00 == adapter default')
    for n, ra, de, z in CL:
        f = OUT / f'{n}.fits'
        if not f.exists(): print(n, 'no rows'); continue
        t = Table.read(f); tab = {k: np.asarray(t[k]) for k in t.colnames}
        tab = {('ALPHA_J2000' if k == 'ALPHA_J2000' else k): v for k, v in tab.items()}
        out = []
        for f1, f2 in itertools.product([False, True], [False, True]):
            try:
                cat = SC.from_table(tab, 'kids1000', z_l=z, flip_e1=f1, flip_e2=f2)
                sd = SC.bin_shear(cat, z, ra, de, rmin=0.25, rmax=3.0, nbins=8)
                ok = np.isfinite(sd.g_t) & (sd.err > 0)
                snr = np.sqrt(np.sum((sd.g_t[ok] / sd.err[ok]) ** 2)) * np.sign(np.sum(sd.g_t[ok] / sd.err[ok] ** 2))
                out.append(f'{int(f1)}{int(f2)}: SN {snr:+5.1f} chi2x {np.sum((sd.g_x[ok] / sd.err[ok]) ** 2) / max(ok.sum(), 1):4.2f}')
                nsrc = sd.n_sel
            except Exception as e:
                out.append(f'{int(f1)}{int(f2)}:ERR {type(e).__name__} {e}'[:60])
        print(f'{n:10s} z={z:.3f} n={len(t):6d} | ' + ' | '.join(out))
