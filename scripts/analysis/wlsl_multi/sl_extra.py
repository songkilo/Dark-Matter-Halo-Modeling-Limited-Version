"""Extra multi-radius SL constraints rebuilt from published parametric models (not in the baseline).
Abell 2390: Abriola+25 (A&A 704, A338, arXiv:2510.17192) model M9, Table 2 + members (Tables B.1, B.2; text file extracted from the paper). Abell 1689: Limousin+07 (ApJ 668, 643) Table 3.
python sl_extra.py maps <a2390.txt>  -> outputs/analysis/wlsl_multi/extra/kdata_extra.json (mean kappa(<R) at 5 radii, z_s = 2) with checks against published masses
python sl_extra.py cubes <model>     -> model grids in extra/
patch(MF, drop) adds the two clusters to multi_fit.Data and removes the SL term of the clusters in drop."""
import sys, json, re, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / 'wlsl')); sys.path.insert(0, str(pathlib.Path(__file__).parent))
import numpy as np, lib, config
X = lib.ROOT / 'outputs/analysis/wlsl_multi/extra'; G = 4.30091e-6                 # kpc (km/s)^2 / Msun
def dpie(x, y, s, rc, rt, q=1.0, pa=0.0):
    """Sigma [Msun/kpc^2]; lengths kpc; q minor/major at fixed mean radius; pa from +x (mean kappa in circles about the centre does not depend on the global orientation)"""
    c, n = np.cos(pa), np.sin(pa); u, v = x * c + y * n, -x * n + y * c; R2 = u ** 2 * q + v ** 2 / q; return s ** 2 / (2 * G) * rt / (rt - rc) * (1 / np.sqrt(rc ** 2 + R2) - 1 / np.sqrt(rt ** 2 + R2))
def nie(x, y, s, rc, q, pa):
    c, n = np.cos(pa), np.sin(pa); u, v = x * c + y * n, -x * n + y * c; return s ** 2 / (2 * G) / np.sqrt(u ** 2 + v ** 2 / q ** 2 + rc ** 2)
def grid(h=0.5, L=320.): a = np.arange(-L, L + h, h) + h / 3; return np.meshgrid(a, a), h * h
def a2390(txt, conv):
    k = 3.67; (x, y), da = grid(); S = conv_nie(x - 2.76 * k, y - 1.20 * k, 1195, 16.7 * k, 0.73, 1.1, conv); t = open(txt, encoding='utf-8').read(); t = t[t.index('Table B.1.'):]; ra0, de0 = 328.403408, 17.695475
    m = [(float(a), float(b), float(c)) for a, b, c in re.findall(r'(328\.\d{6})\s+(17\.\d{6})\s+(?:0\.\d{4}\s+)?(\d{2}\.\d{2})', t)]; al, be = 0.21, 1.2 - 2 * 0.21
    for a, d, mag in m:
        X0, Y0 = -(a - ra0) * np.cos(np.radians(de0)) * 3600 * k, (d - de0) * 3600 * k; f = 10 ** (-0.4 * (mag - 15.37)); s, rt = 288 * f ** al, 16.1 * f ** be
        if abs(a - 328.389480) < 2e-6 and abs(d - 17.699362) < 2e-6: s, rt = 233, 18.2      # G29
        S = S + dpie(x - X0, y - Y0, s, 0.005 * k, rt * k)
    return x, y, S, da, len(m)
def conv_nie(x, y, s, rc, q, pa, conv):
    """conv 'paper': R'^2 = x^2 + y^2/q^2 as printed; 'mean': area-preserving radius"""
    if conv == 'paper': return nie(x, y, s, rc, q, pa)
    c, n = np.cos(pa), np.sin(pa); u, v = x * c + y * n, -x * n + y * c; return s ** 2 / (2 * G) / np.sqrt(u ** 2 * q + v ** 2 / q + rc ** 2)
def a1689():
    k = 3.035; (x, y), da = grid(); q = lambda e: np.sqrt((1 - e) / (1 + e)); S = 0
    for X0, Y0, e, th, rc, rt, s in ((0.5, -8.5, .21, 90.4, 99.4, 1500, 1212.7), (-70.7, 49.1, .7, 78, 66.6, 500, 542.8), (-1.0, .1, .47, 66, 5.2, 128.5, 370.5), (49, 31.5, .7, 113.5, 25.1, 158.3, 220.5), (-45.6, 31.6, .77, 45.5, 17.2, 179.5, 357)):
        S = S + dpie(x - X0 * k, y - Y0 * k, s, rc, rt, q(e), np.radians(th))
    return x, y, S, da
def m2d(x, y, S, da, R): r = np.hypot(x, y); return np.array([(S[r < a]).sum() * da for a in np.atleast_1d(R)])
def patch(MF, drop=()):
    K = json.load(open(X / 'kdata_extra.json')); D0 = MF.Data.__init__; sl0 = MF.Data.sl
    def init(self, MD=None):
        D0(self, MD)
        for m in self.TM:
            for v in K.values(): self.TM[m][v['name']] = np.load(X / f"{v['name'].replace(' ', '_')}__{m}__m.npz")['TH']
        self.multi = [i for i, n in enumerate(self.names) if n in self.TM[next(iter(self.TM))]]
    def sl(self, m, i, im, **kw): return np.zeros_like(sl0(self, m, i, im, **kw)) if self.names[i] in drop else sl0(self, m, i, im, **kw)
    MF.Data.sl = sl
    if not getattr(MF, 'NOEXTRA', False): MF.BYNAME.update({v['name']: v for v in K.values()}); MF.Data.__init__ = init
if __name__ == '__main__':
    import kmap
    if sys.argv[1] == 'maps':
        res = {}; C = config.COSMO
        for conv in ('paper', 'mean'): x, y, S, da, n = a2390(sys.argv[2], conv); print('A2390', conv, 'members', n, 'M(<40 kpc) %.3e (published 1.40e13)  M(<250) %.3e (Richard+10 2.06e14)' % tuple(m2d(x, y, S, da, [40, 250])))
        x1, y1, S1, d1 = a1689(); print('A1689 M(<45 arcsec) %.3e (published 1.91e14 +- 0.27)  M(<250) %.3e (Richard+10 4.69e14)' % tuple(m2d(x1, y1, S1, d1, [45 * 3.035, 250])))
        x, y, S, da, n = a2390(sys.argv[2], 'paper')
        for name, key, k, (x, y, S, da) in (('A2390', 'A2390x', 3.67, (x, y, S, da)), ('Abell 1689', 'A1689x', 3.035, (x1, y1, S1, d1))):
            D = lib.load(name, 'nfw'); z = float(D['z']); th = float(D['thE'][0]); kp = C.angular_diameter_distance(z).value * 1e3 / 206264.806; Rk = kmap.radii(th, z)
            Dl, Ds, Dls = C.angular_diameter_distance(z).value * 1e3, C.angular_diameter_distance(2.).value * 1e3, C.angular_diameter_distance_z1z2(z, 2.).value * 1e3; sc = 299792.458 ** 2 / (4 * np.pi * G) * Ds / (Dl * Dls)
            Rp = Rk * k / kp; kb = m2d(x, y, S, da, Rp) / (np.pi * Rp ** 2) / sc * (k / kp); r = np.linspace(5, 300, 400); kk = m2d(x, y, S, da, r) / (np.pi * r ** 2) / sc * (k / kp); tE = r[np.argmin(abs(kk - 1))] / k
            print(name, 'thE used %.1f, rebuilt model %.1f arcsec' % (th, tE), 'R', np.round(Rk), 'kbar', np.round(kb, 2)); res[key] = dict(name=name, z=z, thE=th, R_kpc=Rk.tolist(), teams={'pub': kb.tolist(), 'pub_copy': kb.tolist()})
        del res['A1689x']      # rejected: misses the published M(<45 arcsec) by more than 10% (member list and PIEMD normalisation not published in Table 3)
        json.dump(res, open(X / 'kdata_extra.json', 'w'), indent=1)
    else:
        import multi_pre as MP; MP.CAC = X
        for v in json.load(open(X / 'kdata_extra.json')).values(): MP.pre(v['name'], sys.argv[2], np.array(v['R_kpc']) / 1000.)
