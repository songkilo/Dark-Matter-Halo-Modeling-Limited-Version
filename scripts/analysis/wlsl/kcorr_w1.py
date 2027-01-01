"""W1 K-correction of the BCG luminosities (observed 3.4 um samples rest-frame 3.4/(1+z) um).
corr(z) = log10[L_W1(no K-correction) / L_W1(rest frame)] for passive templates: mean of the CWW elliptical and the Maraston (2005) 10 Gyr SSP
(EAZY v1.1 sed7), WISE W1 response. python kcorr_w1.py  -> data/kcorr_w1.csv, and rewrites outputs/analysis/wlsl/bcg_phot.csv:
logL_w1 = rest-frame value used by all scripts, logL_w1_obs = value without K-correction (idempotent)."""
import sys, pathlib, warnings; ROOT = pathlib.Path(__file__).resolve().parents[3]; sys.path.insert(0, str(ROOT))
import numpy as np, pandas as pd, config
E = config.DM_EXT / 'eazy-photoz'; TAB = config.DATA_DIR / 'kcorr_w1.csv'
SED = ('templates/CWW+KIN/CWW_E_ext.sed', 'templates/EAZY_v1.1_lines/eazy_v1.1_sed7.dat')
def response():
    L = (E / 'filters/FILTER.RES.latest').read_text().splitlines(); i = next(k for k, l in enumerate(L) if 'RSR-W1' in l); n = int(L[i].split()[0])
    return np.array([[float(x) for x in l.split()[1:3]] for l in L[i + 1:i + 1 + n]]).T
def build():
    lam, t = response(); z = np.round(np.arange(0, 1.0001, 0.02), 2); out = dict(z=z)
    for f, nm in zip(SED, ('cww_e', 'm05_10gyr')):
        a = np.loadtxt(E / f, usecols=(0, 1)); h = lambda q: np.trapezoid(np.interp(lam / (1 + q), a[:, 0], a[:, 1]) * (lam / (1 + q)) ** 2 * t / lam, lam)   # photon-weighted f_nu
        out[nm] = np.log10((1 + z) * np.array([h(q) for q in z]) / h(0))
    d = pd.DataFrame(out); d['corr_dex'] = d[['cww_e', 'm05_10gyr']].mean(axis=1); d.round(5).to_csv(TAB, index=False)
def corr(z): d = pd.read_csv(TAB); return np.interp(z, d.z, d.corr_dex)
if __name__ == '__main__':
    build(); f = ROOT / 'outputs/analysis/wlsl/bcg_phot.csv'; d = pd.read_csv(f)
    if 'logL_w1_obs' not in d: d['logL_w1_obs'] = d.logL_w1
    d['kcorr_dex'] = corr(d.z); d['logL_w1'] = d.logL_w1_obs - d.kcorr_dex; d.to_csv(f, index=False)
    t = pd.read_csv(TAB); print(t[t.z.isin([0.2, 0.4, 0.54])].to_string(index=False)); print('median BCG log M* (M/L 0.6):', round(float((d.logL_w1_obs + np.log10(.6)).median()), 3), '->', round(float((d.logL_w1 + np.log10(.6)).median()), 3))
