"""Fit-readiness table per sample cluster -> outputs/dm_isolation/readiness.{csv,md}.  python scripts/model/readiness.py
ready = gt_final + components + fb.  snr3 = WL S/N(quad) >= 3 (below that profile fits are noise-dominated)."""
import sys, json, re
import os; V2 = '_v2' if os.environ.get('DM_V2') else ''     # DM_V2=1: read *_gt_v2.json, write *_v2 outputs (defaults unchanged)
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); import config
F = lambda n: re.sub(r'[^A-Za-z0-9+.\-_]', '_', n)
O = config.OUT_DIR / 'dm_isolation'; rows = []
for n in pd.read_csv(config.DATA_DIR / 'shear_coverage.csv')['name']:
    k = F(n); g = config.SHAPES_OUT / f'{k}_gt_{'v2' if V2 else 'final'}.json'; c = O / f'components_{k}{V2}.json'
    j = json.load(open(g)) if g.exists() else {}
    rows.append(dict(cluster=n, has_gt=g.exists(), has_components=c.exists(), has_fb='fb' in j, fb=j.get('fb'), snr_quad=j.get('snr_quad')))
d = pd.DataFrame(rows); d['ready'] = d.has_gt & d.has_components & d.has_fb; d['snr3'] = d.ready & (d.snr_quad >= 3)
d.to_csv(O / f'readiness{V2}.csv', index=False)
c = d[['has_gt', 'has_components', 'has_fb', 'ready', 'snr3']].sum()
L = [f'# Fit readiness ({len(d)} sample clusters)', '', f'gt_final {c.has_gt}; components {c.has_components}; fb {c.has_fb}; **ready (all three) {c.ready}**; ready & S/N>=3: {c.snr3}', '',
     f'gt but no components ({(d.has_gt & ~d.has_components).sum()}; components.py skips: no halo mass): ' + ', '.join(d[d.has_gt & ~d.has_components].cluster),
     f'components but no gt ({(~d.has_gt & d.has_components).sum()}): ' + ', '.join(d[~d.has_gt & d.has_components].cluster),
     f'neither ({(~d.has_gt & ~d.has_components).sum()}): ' + ', '.join(d[~d.has_gt & ~d.has_components].cluster), '',
     'Counts are exact set intersections on shear_coverage.csv names (FNAME-sanitised); components.py uses wl_nfw_fallback.csv for clusters without lit/X-ray mass.', '',
     '| ' + ' | '.join(d.columns) + ' |', '|' + '---|' * len(d.columns)] + ['| ' + ' | '.join(map(str, r)) + ' |' for r in d.round(3).values]
(O / f'readiness{V2}.md').write_text('\n'.join(L), encoding='utf-8'); print(c.to_dict())
