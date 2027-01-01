"""Model-agnostic extension (MOCKS ONLY): DM scale = r_-2 (radius where the DM log-density slope = -2) for all 5 models; c_-2 = r200c/r_-2.
r_-2 per model: NFW r_s; Einasto r_-2 (=r_s param); gNFW (2-gamma) r_s; Burkert numeric (~1.52 r0, profiles.Burkert._K); beta r_c*sqrt(2/(3beta-2)) (needs beta>2/3;
the beta grid starts at 0.7, so cluster posteriors with beta<=2/3 are excluded by construction = flagged in docs). The relscan/profiles cubes already store c_-2 for every model.
c definitions in colossus: diemer19 = c200c from NFW fits (r_s); ludlow16 = r200c/r_-2 of the halo profile; both are 200c, so ln c_-2(DM fit) is compared directly.
Model averaging: weights w_m (stacking). Real data: PSIS-LOO weights from outputs/mainfit (loader below, read-only); mocks use a PLACEHOLDER = Bayesian-stacking weights of per-cluster
flat-prior evidences (maximise sum_i log sum_m w_m Z_im) and an equal-weight variant. Averaged posterior = sum_m w_m p_m; 'best' = argmax_m w_m.
python scripts/analysis/multimodel.py run --n 40 --jobs 18 | report"""
import os, sys, glob, time, argparse
for v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'): os.environ.setdefault(v, '1')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from scipy.optimize import minimize
from scipy.special import logsumexp
import mockdm as MD, hier as H, gasdm as G
OUT = MD.ROOT / 'outputs' / 'analysis'; MODELS = ['nfw', 'einasto', 'gnfw', 'burkert', 'beta']
TRUTHS = {'nfw': dict(model='nfw'), 'einasto03': dict(model='einasto', alpha=0.3), 'burkert': dict(model='burkert')}
REF = 'diemer19'


def mainfit_weights(col='weight'):
    """Read-only: real-data PSIS-LOO weights from outputs/mainfit/loo_weights.csv (columns model, weight=stacking on pointwise elpd of the 'main' trend=1 fits, weight_pbma=pseudo-BMA;
    derived from loo_pointwise.npz, since loo.csv only holds per-model elpd totals). None if absent."""
    f = MD.ROOT / 'outputs' / 'mainfit' / 'loo_weights.csv'
    if not f.exists(): return None
    d = pd.read_csv(f); return dict(zip(d.model, d[col] / d[col].sum()))


def stack(logZ):
    """logZ (M,N) per-model per-cluster log evidence -> simplex weights."""
    def f(t): w = np.exp(t - logsumexp(t)); return -logsumexp(np.log(w + 1e-300)[:, None] + logZ, axis=0).sum()
    r = minimize(f, np.zeros(len(logZ)), method='Nelder-Mead' if False else 'BFGS'); return np.exp(r.x - logsumexp(r.x))


SHP_SD = {'einasto': 0.06, 'gnfw': 0.35, 'beta': 0.22}      # 1.5 x the relscan truth shape sd (population width of the learned shape prior)
SHG = MD.RS.SHG


def learned_post(mk, m):
    """Empirical-Bayes learned shape population prior N(mu_a, SHP_SD) (mu_a on a grid maximising the summed evidence); flat for nfw/burkert."""
    if m not in SHP_SD or os.environ.get('MM_SHAPE', 'flat') == 'flat': return MD.posterior(mk, model=m), None     # default: flat shape prior (MM_SHAPE=learned for the empirical-Bayes variant)
    g = SHG[m]; best = None
    for mu in np.linspace(g[0], g[-1], 9):
        p = MD.posterior(mk, model=m, shape_prior=(mu, SHP_SD[m])); t = p['logZ'].sum()
        if best is None or t > best[0]: best = (t, p, mu)
    return best[1], best[2]


def cov(p, x, t):
    s = H.summ(p, x); return float(s['lo68'] <= t <= s['hi68']), float(s['lo95'] <= t <= s['hi95'])


def job(a):
    truth, d, seed, do_gas = a; MD.init(1); spec = dict(delta=d, ref=REF, **TRUTHS[truth]); mk = MD.gen(seed, spec); N = mk['N']; z = mk['z']
    LP = {m: learned_post(mk, m) for m in MODELS}; P = {m: LP[m][0] for m in MODELS}; lz = np.array([P[m]['logZ'] for m in MODELS]); ws = {'stack': stack(lz), 'equal': np.full(5, 0.2)}; mfw = mainfit_weights()
    pdfs = {}; sig = {}; rows = []; hyp = {}
    for m in MODELS:
        h = H.resid_hist(P[m], z, REF); f = H.fit_groups(h, np.zeros(N, int)); pdfs[m] = f['pg'][0]; x = f['mus']; sig[m] = H.sig_summ(f['psig']); hyp[m] = H.dm_joint(h)
    var = {m: pdfs[m] for m in MODELS}
    for k, w in ws.items(): var[f'avg_{k}'] = sum(wi * pdfs[m] for wi, m in zip(w, MODELS))
    var['best'] = pdfs[MODELS[int(np.argmax(ws['stack']))]]
    if mfw: var['avg_mainfit'] = sum(mfw.get(m, 0) * pdfs[m] for m in MODELS); var['avg_pbma'] = sum(mainfit_weights('weight_pbma').get(m, 0) * pdfs[m] for m in MODELS)
    for v, p in var.items():
        s = H.summ(p, x); c68, c95 = cov(p, x, d); rows.append(dict(kind='delta', truth=truth, dtrue=d, seed=seed, variant=v, est=s['mean'], sd=s['sd'], err=s['mean'] - d, c68=c68, c95=c95, sigma=sig.get(v, np.nan)))
    for m, w in zip(MODELS, ws['stack']): rows.append(dict(kind='w', truth=truth, dtrue=d, seed=seed, variant=m, est=w))
    for m in MODELS: rows.append(dict(kind='mu_shape', truth=truth, dtrue=d, seed=seed, variant=m, est=LP[m][1] if LP[m][1] is not None else np.nan))
    if do_gas:
        rng = np.random.default_rng(seed + 777); gs = G.gen_gas(mk, rng); mu_t = G.MU_Q; qp = {}
        for m in MODELS:
            ds, sg = H.draw_hyper(*hyp[m], 6, rng); pm = 0
            for d_, s_ in zip(ds, sg):
                hh = G.pair_hist_pop(gs, P[m], z, 'rc', d_, s_, REF); pm = pm + H.fit_groups(hh, np.zeros(N, int), -3, 3)['pg'][0]
            qp[m] = pm / pm.sum(); xq = np.arange(-3, 3.001, 0.01)
        qv = dict(qp)
        for k, w in ws.items(): qv[f'avg_{k}'] = sum(wi * qp[m] for wi, m in zip(w, MODELS))
        qv['best'] = qp[MODELS[int(np.argmax(ws['stack']))]]
        if mfw: qv['avg_mainfit'] = sum(mfw.get(m, 0) * qp[m] for m in MODELS)
        for v, p in qv.items():
            s = H.summ(p, xq); c68, c95 = cov(p, xq, mu_t); rows.append(dict(kind='q', truth=truth, dtrue=d, seed=seed, variant=v, est=s['mean'], sd=s['sd'], err=s['mean'] - mu_t, c68=c68, c95=c95))
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--n', type=int, default=40); ap.add_argument('--jobs', type=int, default=18); ap.add_argument('--truths', default=','.join(TRUTHS)); ap.add_argument('--out', default='mm_mocks.csv'); a = ap.parse_args()
    if a.cmd == 'run':
        from joblib import Parallel, delayed
        J = [(t, d, s, d == 0.0) for t in a.truths.split(',') for d in (0.0, 0.2) for s in range(a.n)]
        r = Parallel(n_jobs=a.jobs, batch_size=1)(delayed(job)(j) for j in J); pd.DataFrame([x for y in r for x in y]).to_csv(OUT / a.out, index=False)
    print(a.cmd, 'done')


if __name__ == '__main__': main()
