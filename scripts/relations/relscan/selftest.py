"""Self-test: (1) estimator on synthetic Gaussian EIV data (no shear): hierarchical ~unbiased, naive attenuated, null LRT FPR sane;
(2) one tiny shear mock runs and returns finite rows."""
import numpy as np, relscan as R


def synth(rng, rho, N=54, K=80, err=1.0):
    t = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], N); o = t + err * rng.standard_normal((N, 2))
    s = o[:, None, :] + err * rng.standard_normal((N, K, 2)); return o, s[..., 0], s[..., 1]    # flat interim prior: posterior = N(obs, err) (x-sample jitter approx.)


def main():
    rng = np.random.default_rng(1); nr, hr, l0 = [], [], []
    for _ in range(24):
        o, x, y = synth(rng, 0.6); nr.append(np.corrcoef(o.T)[0, 1]); f = R.hfit(x, y, np.zeros_like(x)); hr.append(f['r'])
    print(f'synthetic rho_true=0.6 (err=1): naive {np.mean(nr):.2f}  hier {np.mean(hr):.2f}')
    assert np.mean(nr) < 0.4 and 0.4 < np.mean(hr) < 0.8, 'EIV recovery failed'
    for _ in range(30):
        o, x, y = synth(rng, 0.0); a = R.hfit(x, y, np.zeros_like(x)); b = R.hfit(x, y, np.zeros_like(x), fix_r=0.0); l0.append(2 * (a['ll'] - b['ll']))
    fpr = float(np.mean(np.array(l0) > 3.84)); print(f'synthetic null LRT FPR(chi2 3.84) = {fpr:.2f}'); assert fpr < 0.25
    assert len(R.all_pairs()) > 150
    rows = R.run_mock({'truth': 'nfw'}, 0, pairs=[('nfw.M', 'nfw.c'), ('nfw.rs', 'z'), ('rc', 'Mstar')], ref=False)
    assert len(rows) == 3 and all(np.isfinite(r['hr']) and np.isfinite(r['nr']) for r in rows); print('mock ok', [round(r['hr'], 2) for r in rows]); print('SELFTEST PASS')
