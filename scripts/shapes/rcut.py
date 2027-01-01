"""Apply config.R_INNER_MIN: drop WL bins with R_bin < R_min from *_gt_v2.json (and *_gt_final.json with --final), recompute snr_quad.
Idempotent: originals kept under key 'uncut' (first run). python scripts/shapes/rcut.py [--final]; then rerun wl_summary / wl_nfw_fallback / components / readiness (DM_V2=1)."""
import sys, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
import config
from shapes.wl_final import FNAME
V1 = ['R_bin', 'g_t', 'g_x', 'err', 'dSigma_t', 'dSigma_err', 'sc_bar', 'n_bin', 'boost', 'boost_err', 'boost_applied']
def apply(f, rmin):
    J = json.load(open(f)); U = J.get('uncut') or {k: J[k] for k in V1 + ['R_edges', 'cov_total', 'cov_lss', 'snr_quad', 'snr_noboost', 'snr_with_lss', 'n_src'] if k in J}
    Rb = np.array(U['R_bin']); keep = Rb >= rmin; i = np.where(keep)[0]
    for k in V1:
        if k in U: J[k] = np.array(U[k])[keep].tolist()
    J['R_edges'] = np.array(U['R_edges'])[list(i) + [i[-1] + 1]].tolist()
    for k in ('cov_total', 'cov_lss'): J[k] = np.array(U[k])[np.ix_(keep, keep)].tolist()
    g = np.array(J['g_t']); ok = np.isfinite(g); C = np.array(J['cov_total'])[np.ix_(ok, ok)]
    J['snr_quad'] = float(np.sqrt(g[ok] @ np.linalg.solve(C, g[ok]))); J['snr_noboost'] = J['snr_quad']; J['snr_with_lss'] = J['snr_quad'] * U['snr_with_lss'] / U['snr_quad']
    J['R_inner_min'] = rmin; J['uncut'] = U; json.dump(J, open(f, 'w'), indent=1, default=float)
    return U['snr_quad'], J['snr_quad'], int(keep.sum()), len(keep)
if __name__ == '__main__':
    for n, r in config.R_INNER_MIN.items():
        for tag in (['v2', 'final'] if '--final' in sys.argv else ['v2']):
            f = config.SHAPES_OUT / f'{FNAME(n)}_gt_{tag}.json'
            if f.exists(): print(n, tag, 'snr %.2f -> %.2f, bins %d/%d' % apply(f, r))
