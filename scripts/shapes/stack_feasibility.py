"""Estimate-only stacked DeltaSigma S/N from *_gt_final.json (GLS over clusters, full cov). Writes outputs/shapes/stack_feasibility.md"""
import json, re, sys, glob
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT))
import config
OUT = config.SHAPES_OUT
n = lambda s: re.sub(r'[^a-z0-9]', '', s.lower())
lit = pd.read_csv(config.DATA_DIR / 'wl_literature' / 'wl_lit_masses.csv')
lit = lit.groupby(lit.cluster.map(n)).M500c_Msun.median()
hse = pd.read_csv(config.OUTPUTS_DIR / 'xray' / 'hse_masses.csv') if hasattr(config, 'OUTPUTS_DIR') else pd.read_csv(ROOT / 'outputs/xray/hse_masses.csv')
hse = hse.set_index(hse.name.map(n)).M500_adopted_Msun
def mass(c):
    k = n(c)
    for s, nm in ((lit, 'pub'), (hse, 'xray')):
        for kk in (k, k.replace('abell0', 'a')):
            if kk in s.index and np.isfinite(s[kk]): return float(s[kk]), nm
    return np.nan, ''
rows = []
for f in sorted(glob.glob(str(OUT / '*_gt_final.json'))):
    d = json.load(open(f)); sc = np.array(d['sc_bar']); C = np.array(d['cov_total']) / np.outer(sc, sc)
    m, ms = mass(d['cluster'])
    rows.append(dict(c=d['cluster'], z=d['z_l'], M=m, ms=ms, R=np.array(d['R_bin']), d=np.array(d['dSigma_t']), C=C, snr=d['snr_with_lss']))
R0 = rows[0]['R']
def stack(sel):
    A = 0; b = 0
    for r in sel:
        ok = np.isfinite(r['d']) & np.isfinite(np.diag(r['C'])) & (np.diag(r['C']) > 0); ok &= np.isfinite(r['C']).all(1) | ~ok
        Ci = np.zeros_like(r['C']); Ci[np.ix_(ok, ok)] = np.linalg.inv(r['C'][np.ix_(ok, ok)]); A = A + Ci; b = b + Ci @ np.where(ok, r['d'], 0)
    Cs = np.linalg.inv(A); ds = Cs @ b
    t = 1 / R0; w = np.linalg.solve(Cs, t)
    return ds, Cs, np.sqrt(max(ds @ np.linalg.solve(Cs, ds), 0)), (w @ ds) / np.sqrt(t @ w), np.sqrt(np.sum([r['snr'] ** 2 for r in rows if r in sel]))
bins = {'all measured': rows,
        'z<0.25': [r for r in rows if r['z'] < 0.25], 'z>=0.25': [r for r in rows if r['z'] >= 0.25]}
mm = [r for r in rows if np.isfinite(r['M'])]
if mm:
    q = np.quantile([r['M'] for r in mm], [1 / 3, 2 / 3])
    bins['M500 low (n/a for %d clusters)' % (len(rows) - len(mm))] = [r for r in mm if r['M'] < q[0]]
    bins['M500 mid'] = [r for r in mm if q[0] <= r['M'] < q[1]]
    bins['M500 high'] = [r for r in mm if r['M'] >= q[1]]
bins['per-cluster snr>=3'] = [r for r in rows if r['snr'] >= 3]
L = ['# Stacked Delta Sigma S/N feasibility (estimate only; main method unchanged)', '',
     'Inputs: `*_gt_final.json` dSigma_t (Sigma_crit-weighted), cov_total/(sc_i sc_j) (shape noise + Limber LSS), identical 8 log bins 0.25-2.2 Mpc physical.',
     'Stack: GLS per bin set, C_s=(sum C_i^-1)^-1, d_s=C_s sum C_i^-1 d_i (clusters independent; no cluster-to-cluster LSS covariance, no mass rescaling, so high-mass clusters dominate). '
     'S/N_quad = sqrt(d_s^T C_s^-1 d_s) (null test, biased up by noise); S/N_1/R = template (dSigma ~ 1/R) amplitude S/N (unbiased); quad-sum = sqrt(sum per-cluster S/N_LSS^2) for reference.',
     'Mass used for binning only: published WL M500c median (wl_lit_masses.csv), fallback X-ray adopted M500 (hse_masses.csv); tertiles of available. Sigma_crit scale set by each cluster z.', '',
     '| bin | N | median z | S/N_quad | S/N_1/R | quad-sum of per-cluster |', '|---|---|---|---|---|---|']
for k, s in bins.items():
    if len(s) < 2: continue
    ds, Cs, sq, st, qs = stack(s); L.append(f'| {k} | {len(s)} | {np.median([r["z"] for r in s]):.2f} | {sq:.1f} | {st:.1f} | {qs:.1f} |')
if mm: L += ['', f'M500 tertile edges: {q[0]:.2e}, {q[1]:.2e} Msun; mass available for {len(mm)}/{len(rows)} clusters (pub: {sum(r["ms"]=="pub" for r in mm)}, xray: {sum(r["ms"]=="xray" for r in mm)}).']
ds, Cs, *_ = stack(rows)
L += ['', 'Stacked dSigma(R) all measured [1e13 Msun/Mpc^2] (R_mpc: value +- err): ' + '; '.join(f'{r:.2f}: {v/1e13:.1f}+-{e/1e13:.1f}' for r, v, e in zip(R0, ds, np.sqrt(np.diag(Cs))))]
L += ['', 'Caveats: unweighted-by-mass stack mixes cluster scales (z 0.1-0.7; S/N below the sum of independent clusters if profiles differ); a mass-rescaled stack (dSigma/M^(2/3) or R/R200 scaling) would need a model choice. Homogeneity: own-KSB, HSC, KiDS calibrations differ; per-cluster calibration m not propagated into stack.']
(OUT / 'stack_feasibility.md').write_text('\n'.join(L) + '\n', encoding='utf-8'); print('\n'.join(L[8:20]))
