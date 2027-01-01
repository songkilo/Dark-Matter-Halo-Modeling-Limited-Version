"""Per-cluster mass-prior variants applied to a FLAT-prior node posterior ps (M,lnc,w,logZ): flat / lit N(lit,0.3) / pop = empirical-Bayes N(mu,s) fitted to the
sample's own mass likelihoods (max of prod_i int L_i(M) N(M;mu,s) dM over a (mu,s) grid; flat in c, no c-M trend). Rule applied identically to mocks and real data."""
import numpy as np
from scipy.special import logsumexp
MB = np.arange(13.5, 16.01, 0.05)


def eb_fit(ps):
    ed = np.append(MB - 0.025, MB[-1] + 0.025); lik = np.array([np.histogram(m, ed, weights=w)[0] for m, w in zip(ps['M'], ps['w'])]); lik = np.log(np.maximum(lik / lik.sum(1, keepdims=True), 1e-300))
    best = None
    for mu in np.arange(13.9, 15.61, 0.05):
        for s in np.arange(0.08, 1.0, 0.04):
            lp = -0.5 * ((MB - mu) / s) ** 2 - np.log(s); t = logsumexp(lik + lp[None], axis=1).sum()
            if best is None or t > best[0]: best = (t, mu, s)
    return best[1], best[2]


def reweight(ps, mu, s, centre=None):
    c = mu if centre is None else centre[:, None]; w = ps['w'] * np.exp(-0.5 * ((ps['M'] - c) / s) ** 2); w = w / w.sum(1, keepdims=True); return dict(ps, w=w)


def variants(ps0, lit):
    mu, s = eb_fit(ps0); return {'flat': ps0, 'lit': reweight(ps0, None, 0.3, np.asarray(lit)), 'pop': reweight(ps0, mu, s)}, (mu, s)
