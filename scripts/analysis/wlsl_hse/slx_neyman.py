"""Neyman limit for the Bayesian limits of slx_sidm.py, with the baseline mocks (which carry the baseline SL constraints, so approximate for the variants)."""
import json, sys, pathlib, numpy as np, pandas as pd
A = pathlib.Path(__file__).resolve().parents[3] / 'outputs/analysis'
D = pd.concat([pd.read_csv(f) for f in (A / 'sidm').glob('mockX_trix_sm*_r0.05_*.csv') if not f.name.endswith('_0_1.csv')]).drop_duplicates(['tag', 'rep'])
t = np.array(sorted(D.truth.unique())); print('truths', t, 'n', D.groupby('truth').size().tolist()); out = {}
u = {'base': json.load(open(A / 'sidm/realX_base.json'))['ul95'], 'no_A383': json.load(open(A / 'robustness/sjack_summary.json'))['ul95']['Abell 383'], **{v: json.load(open(A / f'robustness/slx_{v}_sidm.json'))['ul95'] for v in ('M', 'D', 'MD')}}
for v, r in u.items():
    P = np.array([(D[D.truth == x].ul95 <= r).mean() for x in t]); k = [i for i in range(len(t) - 1) if P[i] >= .05 > P[i + 1]]      # last crossing (conservative), as in collect17.py
    out[v] = dict(ul95=r, neyman=float(t[k[-1]] + (.05 - P[k[-1]]) * (t[k[-1] + 1] - t[k[-1]]) / (P[k[-1] + 1] - P[k[-1]])) if k else None); print(v, out[v], np.round(P, 3))
json.dump(out, open(A / 'robustness/slx_neyman.json', 'w'), indent=1)
