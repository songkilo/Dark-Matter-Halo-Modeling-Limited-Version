"""Empirical residual calibration anchored on HSC Y3 (Abell 1689) + stricter-cut tests.
   python scripts/shapes/hsc_empirical.py [--nboot 300]  -> outputs/shapes/A1689_hsc_empirical.json (summaries only), data/shapes/hsc_residual.json
Model: ours_gt,i = (1 + m_res(S/N_i, size_i)) * HSC_gt,i  on identical galaxies (cluster background sample), with
    m_res = a + b ln(S/N / 20) + c ln(size_ratio / 1.6),
fitted with a *deterministic shear template* T(R) = (R/Mpc)^-0.9 as the regressor (avoids attenuation by HSC shape noise):
    gt_ours,i = T_i * sum_k beta_k f_ik,  gt_HSC,i = T_i * s_H  ->  1 + m_res = (sum_k beta_k f_k) / s_H.
Ratios in bins use sum(w T gt_o)/sum(w T gt_H).  Errors: galaxy bootstrap of the whole procedure (incl. s_H)."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
import config, shear_cat as SC
from scipy.spatial import cKDTree
from shapes import hsc_validate as HV

rng = np.random.default_rng(7)
RMIN_FIT = 0.54          # Mpc, inner bins carry no weight


def build(ours_loader=None, tag=''):
    """Matched, background, sane-shear galaxy table with per-galaxy tangential components."""
    O, cen = HV.load_ours()
    H = HV.load_hsc()
    fx = np.cos(np.radians(HV.DEC0))
    d, j = cKDTree(np.c_[H['ra'] * fx, H['dec']]).query(np.c_[O['ra'] * fx, O['dec']])
    mt = d * 3600 <= 0.5
    order = np.argsort(d); seen = set(); keep = np.zeros(len(d), bool)
    for i in order:
        if mt[i] and j[i] not in seen:
            seen.add(j[i]); keep[i] = True
    mi, mj = np.where(keep)[0], j[keep]
    go = np.array([O['e1'][mi] / O['sens'][mi], O['e2'][mi] / O['sens'][mi]])
    gh = np.array([(H['e1'][mj] - H['c1'][mj]) / H['sens'][mj], (H['e2'][mj] - H['c2'][mj]) / H['sens'][mj]])
    sigh2 = (H['sig'][mj] / (2 * H['R'][mj])) ** 2
    w = 1 / (0.26 ** 2 + sigh2 + np.array(O['sigma_g'][mi]) ** 2)
    x, y = HV.tp(O['ra'][mi], O['dec'][mi])
    phi = np.arctan2(y, x)
    dA = SC.d_ang(HV.Z_L)
    R = np.hypot(x, y) * dA
    c2, s2 = np.cos(2 * phi), np.sin(2 * phi)
    gto = -(go[0] * c2 + go[1] * s2); gth = -(gh[0] * c2 + gh[1] * s2)
    ok = (H['zphot'][mj] > HV.Z_L + 0.1) & (np.abs(go).max(0) < 1.5)
    T = dict(R=R, phi=phi, gto=gto, gth=gth, w=w, snr=O['snr'][mi], size=O['size_ratio'][mi], mag=O['mag'][mi], tile=O['tile'][mi],
             res_h=H['res'][mj], sigh=np.sqrt(sigh2), sigo=np.array(O['sigma_g'][mi]), x=x, y=y, e1o=go[0], e2o=go[1], e1h=gh[0], e2h=gh[1],
             idx_o=mi, idx_h=mj, ok=ok)
    return T, O, H


def feats(T, i, kind):
    u = np.log(T['snr'][i] / 20.0); v = np.log(T['size'][i] / 1.6)
    one = np.ones(len(u))
    uc = np.clip(u, -0.7, 0.9)           # bounded S/N feature (S/N 10 ... 49): no extrapolation at high S/N
    lo = (T['snr'][i] < 19.0).astype(float)
    return {'const': [one], 'snr': [one, u], 'snr_size': [one, u, v], 'size': [one, v], 'snrc': [one, uc], 'step': [one, lo],
            'snrc_size': [one, uc, v]}[kind]


def fit_res(T, i, kind='snr', ww=None):
    """Return theta (m_res coefficients) for galaxy index set i."""
    tm = (T['R'][i] / 1.0) ** -0.9
    w = T['w'][i] if ww is None else ww
    ok = T['R'][i] > RMIN_FIT
    i, tm, w = i[ok], tm[ok], w[ok]
    F = np.stack(feats(T, i, kind), 1)
    sH = (w * tm * T['gth'][i]).sum() / (w * tm ** 2).sum()
    X = F * tm[:, None]
    beta = np.linalg.solve((X * w[:, None]).T @ X, (X * w[:, None]).T @ T['gto'][i])
    th = beta / sH; th[0] -= 1.0
    return th


def mres(theta, T, i, kind):
    F = np.stack(feats(T, i, kind), 1)
    return F @ theta


def ratio_bins(T, i, ww=None):
    tm = (T['R'][i]) ** -0.9; w = T['w'][i] if ww is None else ww
    ok = T['R'][i] > RMIN_FIT
    return (w * tm * T['gto'][i])[ok].sum() / (w * tm * T['gth'][i])[ok].sum()


def boot_err(fn, idx, nb):
    vals = np.array([fn(rng.choice(idx, len(idx))) for _ in range(nb)])
    return vals.std(0), vals


def main(nboot=300, snrmin=10.0, write=False):
    t0 = time.time()
    T, O, H = build()
    base = np.where(T['ok'] & (T['snr'] >= snrmin))[0]
    out = dict(n_bg=int(len(base)), snrmin=snrmin)
    # ---- baseline ratio (template estimator)
    out['ratio_all'] = float(ratio_bins(T, base)); out['ratio_all_err'] = float(boot_err(lambda ix: ratio_bins(T, ix), base, nboot)[0])
    # ---- by S/N and size bins
    def binned(q, edges):
        rows = []
        for a, b in zip(edges[:-1], edges[1:]):
            s = base[(T[q][base] >= a) & (T[q][base] < b)]
            e, _ = boot_err(lambda ix: ratio_bins(T, ix), s, nboot // 2)
            rows.append(dict(lo=float(a), hi=float(b), n=int(len(s)), ratio=float(ratio_bins(T, s)), err=float(e)))
        return rows
    out['ratio_vs_snr'] = binned('snr', [10, 14, 19, 27, 40, 70, 1e5])
    out['ratio_vs_size'] = binned('size', [1.15, 1.35, 1.55, 1.8, 2.2, 1e3])
    # ---- scatter of the per-galaxy difference (for weights)
    dd = T['gto'] - T['gth']
    out['rms_diff_vs_snr'] = [float(np.sqrt(np.mean(dd[base][(T['snr'][base] >= a) & (T['snr'][base] < b)] ** 2))) for a, b in zip([10, 14, 19, 27, 40, 70], [14, 19, 27, 40, 70, 1e5])]
    out['rms_gth_vs_snr'] = [float(np.sqrt(np.mean(T['gth'][base][(T['snr'][base] >= a) & (T['snr'][base] < b)] ** 2))) for a, b in zip([10, 14, 19, 27, 40, 70], [14, 19, 27, 40, 70, 1e5])]
    # ---- full-sample fits (kinds) with bootstrap errors
    out['fit'] = {}
    for kind in (('const', 'snr', 'snrc', 'step', 'snrc_size') if snrmin < 19 else ('const', 'snr', 'snrc')):
        th = fit_res(T, base, kind)
        e, bs = boot_err(lambda ix: fit_res(T, ix, kind), base, nboot)
        out['fit'][kind] = dict(theta=th.tolist(), err=e.tolist(), cov=np.cov(bs.T).tolist() if bs.ndim > 1 else None)
    # ---- split-half validation: tiles rows (r0/r1), azimuth halves, random halves (x20)
    row = (T['tile'] >= 3)
    az = np.cos(T['phi'] - 0.3) > 0
    splits = {'tile_rows': row, 'azimuth': az}
    out['split'] = {}
    sb = [max(10, snrmin), 27, 45, 1e5] if snrmin >= 19 else [10, 19, 37, 1e5]
    def apply_eval(kind, A, B):
        th = fit_res(T, A, kind)
        m = mres(th, T, B, kind)
        w = T['w'][B]
        # corrected ours = gto / (1+m)  -> ratio on B (overall and by S/N)
        tm = T['R'][B] ** -0.9; okk = T['R'][B] > RMIN_FIT
        def rat(sel, corr):
            g = T['gto'][B] / (1 + m) if corr else T['gto'][B]
            s = sel & okk
            return (w * tm * g)[s].sum() / (w * tm * T['gth'][B])[s].sum()
        res = dict(theta=th.tolist(), before=float(rat(np.ones(len(B), bool), False)), after=float(rat(np.ones(len(B), bool), True)))
        for lo, hi in zip(sb[:-1], sb[1:]):
            s = (T['snr'][B] >= lo) & (T['snr'][B] < hi)
            res[f'before_{lo}'] = float(rat(s, False)); res[f'after_{lo}'] = float(rat(s, True))
        return res
    for nm, half in splits.items():
        A = base[half[base]]; B = base[~half[base]]
        out['split'][nm] = {}
        for kind in (('const', 'snrc', 'step') if snrmin < 19 else ('const', 'snrc')):
            r1_ = apply_eval(kind, A, B); r2_ = apply_eval(kind, B, A)
            out['split'][nm][kind] = dict(fitA_testB=r1_, fitB_testA=r2_, nA=int(len(A)), nB=int(len(B)))
    # random halves: mean over 100 splits of the cross-validated residual ratio after correction (S/N bins)
    for kind in (('const', 'snrc', 'step') if snrmin < 19 else ('const', 'snrc')):
        aft = []; bef = []; aft_b = []
        for _ in range(100):
            p = rng.permutation(base); A, B = p[:len(p) // 2], p[len(p) // 2:]
            r = apply_eval(kind, A, B); aft.append(r['after']); bef.append(r['before'])
            aft_b.append([r[f'after_{lo}'] for lo in sb[:-1]])
        out.setdefault('random_split', {})[kind] = dict(before_mean=float(np.mean(bef)), after_mean=float(np.mean(aft)), after_std=float(np.std(aft)),
                                                       after_by_snr_mean=np.mean(aft_b, 0).tolist(), after_by_snr_std=np.std(aft_b, 0).tolist())
    # ---- stricter cuts
    out['cuts'] = []
    n0 = len(base); neff0 = (T['w'][base]).sum()
    for smin in (10, 15, 20, 25, 30):
        for zmin in (1.15, 1.4, 1.7):
            s = base[(T['snr'][base] >= smin) & (T['size'][base] >= zmin)]
            e, _ = boot_err(lambda ix: ratio_bins(T, ix), s, nboot // 2)
            out['cuts'].append(dict(snr_min=smin, size_min=zmin, n=int(len(s)), frac_n=float(len(s) / n0), frac_w=float(T['w'][s].sum() / neff0),
                                    ratio=float(ratio_bins(T, s)), err=float(e)))
    out['seconds'] = time.time() - t0
    # weight sensitivity of the constant fit: weights 1/var(d) vs common
    dd2 = (T['gto'] - T['gth']) ** 2
    Xv = np.c_[np.ones(len(base)), 1 / T['snr'][base] ** 2]; cv = np.linalg.lstsq(Xv, dd2[base], rcond=None)[0]
    wv = 1 / np.maximum(Xv @ cv, 1e-3)
    wfull = np.zeros(len(T['snr'])); wfull[base] = wv
    out['const_fit_invvar_weights'] = float(fit_res(T, base, 'const', wfull[base])[0])
    wo_ = np.zeros(len(T['snr'])); wo_[base] = 1 / (0.26 ** 2 + T['sigo'][base] ** 2)
    out['const_fit_ours_weights'] = float(fit_res(T, base, 'const', wo_[base])[0])
    suffix = '' if snrmin <= 10 else f'_snr{int(snrmin)}'
    json.dump(out, open(config.SHAPES_OUT / f'A1689_hsc_empirical{suffix}.json', 'w'), indent=1)
    if write:
        th = out['fit']['const']
        json.dump(dict(model='const', m_res=th['theta'][0], m_res_err_stat=th['err'][0], snr_min=snrmin, source='A1689 HSC Y3 (hsc_empirical.py)',
                       made=time.strftime('%Y-%m-%d %H:%M'), n_gal=int(len(base))), open(ROOT / 'data' / 'shapes' / 'hsc_residual.json', 'w'), indent=1)
    print('const fit weights: common', out['fit']['const']['theta'][0], 'invvar', out['const_fit_invvar_weights'], 'ours', out['const_fit_ours_weights'])
    print(f"all: ratio {out['ratio_all']:.3f} +- {out['ratio_all_err']:.3f} (n={out['n_bg']})")
    print('vs snr', [(r['lo'], r['n'], round(r['ratio'], 3), round(r['err'], 3)) for r in out['ratio_vs_snr']])
    print('vs size', [(round(r['lo'], 2), r['n'], round(r['ratio'], 3), round(r['err'], 3)) for r in out['ratio_vs_size']])
    print('rms diff', np.round(out['rms_diff_vs_snr'], 3).tolist(), 'rms gth', np.round(out['rms_gth_vs_snr'], 3).tolist())
    for k, v in out['fit'].items():
        print('fit', k, np.round(v['theta'], 3).tolist(), '+-', np.round(v['err'], 3).tolist())
    for nm, d in out['split'].items():
        for k, v in d.items():
            print('split', nm, k, 'A->B', round(v['fitA_testB']['before'], 3), '->', round(v['fitA_testB']['after'], 3), ' B->A', round(v['fitB_testA']['before'], 3), '->', round(v['fitB_testA']['after'], 3))
    for k, v in out['random_split'].items():
        print('random', k, round(v['before_mean'], 3), '->', round(v['after_mean'], 3), '+-', round(v['after_std'], 3), 'by snr', np.round(v['after_by_snr_mean'], 3).tolist(), np.round(v['after_by_snr_std'], 3).tolist())
    for r in out['cuts']:
        print('cut', r)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--nboot', type=int, default=300); ap.add_argument('--snrmin', type=float, default=10.0); ap.add_argument('--write', action='store_true')
    a = ap.parse_args(); main(a.nboot, a.snrmin, a.write)
