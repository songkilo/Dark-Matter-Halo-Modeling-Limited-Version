"""Minimal template photo-z (EAZY v1.1 SED1-7 templates, HSC grizy approx. box filters, 5% error floor, z-prior). P(z) on a grid.
 fit(fnu_uJy[N,5], err[N,5], iab[N]) -> zgrid, P[N,nz].  Filters are APPROXIMATE (no HSC response files offline): lambda_eff / width below."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import config
import numpy as np
from pathlib import Path
TPL = config.DM_EXT / 'eazy-photoz/templates/EAZY_v1.1_lines'
BANDS = dict(g=(4816, 1380), r=(6234, 1540), i=(7741, 1480), z=(8912, 770), y=(9780, 790))
ZG = np.arange(0.02, 3.001, 0.02)
def _resp(lam, c, w): return 0.5 * (np.tanh((lam - (c - w / 2)) / 60) - np.tanh((lam - (c + w / 2)) / 60))
def model_grid():
    """F[z, T, band] in f_nu (arbitrary normalisation: template f_lambda*lambda^2/c)."""
    lam = np.arange(3000., 12000., 5.); R = [_resp(lam, *BANDS[b]) for b in 'grizy']; out = np.zeros((len(ZG), 7, 5))
    for t in range(7):
        d = np.loadtxt(TPL / f'eazy_v1.1_sed{t + 1}.dat'); lr, fl = d[:, 0], d[:, 1]
        for k, z in enumerate(ZG):
            fo = np.interp(lam / (1 + z), lr, fl, left=0, right=0) / (1 + z)
            lrest = lam / (1 + z); tr = np.where(lrest < 1216, np.exp(-0.0036 * (lam / 1216) ** 3.46), 1.0); tr = np.where(lrest < 912, 0, tr)
            fnu = fo * tr * lam ** 2
            for j in range(5): out[k, t, j] = np.sum(fnu * R[j] / lam) / np.sum(R[j] / lam)
    return out
def fit(f, e, iab, floor=0.05, chunk=4000):
    M = model_grid(); N = len(f); P = np.zeros((N, len(ZG)), np.float32)
    for a in range(0, N, chunk):
        ff, ee = f[a:a + chunk], np.sqrt(e[a:a + chunk] ** 2 + (floor * np.abs(f[a:a + chunk])) ** 2)
        w = 1 / ee ** 2; lnL = np.empty((len(ff), len(ZG), 7))
        for k in range(len(ZG)):
            for t in range(7):
                m = M[k, t]; amp = np.maximum((ff * m * w).sum(1) / np.maximum((m ** 2 * w).sum(1), 1e-300), 0)
                lnL[:, k, t] = -0.5 * (((ff - amp[:, None] * m) ** 2) * w).sum(1)
        mx = lnL.max((1, 2), keepdims=True); L = np.exp(lnL - mx).sum(2)
        z0 = np.clip(0.25 + 0.07 * (iab[a:a + chunk] - 21), 0.12, 0.6)[:, None]
        pr = ZG[None] ** 2 * np.exp(-(ZG[None] / z0) ** 1.5); L = L * pr; P[a:a + chunk] = L / L.sum(1, keepdims=True)
    return ZG, P
