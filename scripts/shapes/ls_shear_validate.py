"""Compare LS-Tractor DeltaSigma with own/HSC/KiDS DeltaSigma (*_gt_final.json) for shared clusters, for several calibration variants.
   python scripts/shapes/ls_shear_validate.py   -> outputs/shapes/ls_shear_validation.md/.csv
Amplitude A: d_LS = A d_ref, weighted LS with diag(err_LS^2 + A^2 err_ref^2 ~ err_LS^2+err_ref^2); chi2 of d_LS-d_ref (diag, samples overlap -> conservative)."""
import json, sys, itertools
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts')); sys.path.insert(0, str(ROOT / 'scripts' / 'shapes'))
import config, ls_shear as L
from shapes import wl_final as W
OUT = config.SHAPES_OUT
cov = pd.read_csv(config.DATA_DIR / 'shear_coverage.csv').dropna(subset=['ra', 'dec'])
VAR = {'divide': dict(calib='divide'), 'multiply': dict(calib='multiply'), 'none': dict(calib='none'), 'divide_mag22': dict(calib='divide', magcut=22.0),
       'divide_mag21.5': dict(calib='divide', magcut=21.5), 'flip_both_signs': dict(calib='divide', e1sign=1, e2sign=-1)}
rows = []; pool = {}
for n in cov['name']:
    ref = OUT / f'{W.FNAME(n)}_gt_final.json'
    if not ref.exists() or not (L.LSDIR / f'{W.FNAME(n)}.fits').exists(): continue
    r0 = json.load(open(ref))
    if not np.isfinite(r0.get('snr_with_lss', np.nan)): continue
    row = cov[cov['name'] == n].iloc[0]
    for v, kw in VAR.items():
        try:
            r = L.run(row, '', write=False, **kw)
        except Exception as e:
            print(n, v, 'FAIL', repr(e)[:100]); continue
        d, e, d0, e0 = (np.array(x, float) for x in (r['dSigma_t'], r['dSigma_err'], r0['dSigma_t'], r0['dSigma_err']))
        ok = np.isfinite(d) & np.isfinite(e) & np.isfinite(d0) & np.isfinite(e0) & (e > 0)
        if ok.sum() < 4: continue
        w = 1 / (e[ok] ** 2 + e0[ok] ** 2); A = np.sum(w * d[ok] * d0[ok]) / np.sum(w * d0[ok] ** 2); sA = 1 / np.sqrt(np.sum(w * d0[ok] ** 2))
        chi = float(np.sum((d[ok] - d0[ok]) ** 2 * w)); chiA = float(np.sum((d[ok] - A * d0[ok]) ** 2 * w))
        rows.append(dict(cluster=n, variant=v, route_ref=r0['route'][:28], n_ls=r['n_src'], snr_ls=r['snr_with_lss'], snr_ref=r0['snr_with_lss'], ratio=A, ratio_err=sA, chi2_diff=chi, chi2_ratio=chiA, dof=int(ok.sum()),
                         chi2x_ls=r['chi2x_per_dof'], b0=r['boost'][0]))
df = pd.DataFrame(rows); df.to_csv(OUT / 'ls_shear_validation.csv', index=False)
L2 = ['# LS Tractor vs own/HSC DeltaSigma validation', '', 'ratio = amplitude A in dSigma_LS = A * dSigma_ref (ref: *_gt_final.json). Pooled = inverse-variance mean over clusters with ratio_err<0.5.', '',
      '| variant | N | pooled ratio | chi2 diff / dof (sum) | chi2 after scaling A / dof |', '|---|---|---|---|---|']
for v, g in df.groupby('variant', sort=False):
    g2 = g[g.ratio_err < 0.5]; w = 1 / g2.ratio_err ** 2
    pr = (w * g2.ratio).sum() / w.sum(); pe = 1 / np.sqrt(w.sum())
    L2.append(f'| {v} | {len(g2)} | {pr:.2f} +- {pe:.2f} | {g.chi2_diff.sum():.0f}/{g.dof.sum()} | {g.chi2_ratio.sum():.0f}/{g.dof.sum()} |')
L2 += ['', '## Per cluster (variant divide)', '', '| cluster | ref | n_LS | S/N LS | S/N ref | ratio | chi2 diff/dof | chi2 cross LS /dof |', '|---|---|---|---|---|---|---|---|']
for _, r in df[df.variant == 'divide'].iterrows():
    L2.append(f"| {r.cluster} | {r.route_ref} | {r.n_ls} | {r.snr_ls:.1f} | {r.snr_ref:.1f} | {r.ratio:.2f} +- {r.ratio_err:.2f} | {r.chi2_diff:.1f}/{r.dof} | {r.chi2x_ls:.2f} |")
(OUT / 'ls_shear_validation.md').write_text('\n'.join(L2) + '\n', encoding='utf-8'); print('\n'.join(L2[:12]))
