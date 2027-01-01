"""Neyman calibration of the common-core limit from core_mock_*.csv.  python core_cal.py next <truth> (first missing rep) | sum
Statistic = Bayesian 95% limit with the flat prior in r_core; limit = the simulated r_core next above the largest one that >= 5% of the mocks accept (statistic <= the observed one), i.e. the upper end of the grid step in which the crossing lies; `accepted` = the lower end.
The first version interpolated a monotone fit and gave no crossing for the baseline (3.8% already at 25 kpc); replaced by this more conservative rule."""
import sys, glob, json, numpy as np, pandas as pd, acc_lib as A
O = A.OUTD
def get(t): F = glob.glob(str(O / f'core_mock_{t}_*.csv')); return pd.concat([pd.read_csv(f) for f in F]).drop_duplicates('rep').sort_values('rep') if F else pd.DataFrame(dict(rep=[]))
if __name__ == '__main__':
    if sys.argv[1] == 'next': print(len(get(sys.argv[2])))
    else:
        T = [t for t in (0, 16, 25, 40, 63, 100, 158) if len(get(t))]; D = {t: get(t) for t in T}; out = {}
        ob = {v: json.load(open(O / f'core_common{s}.json'))['ul95_linprior'] for v, s in (('base', ''), ('M', '_M'), ('salp', '_salp'), ('r100', '_r100'))}
        for t in T: assert list(D[t].rep) == list(range(len(D[t]))); print(t, 'n', len(D[t]), 'median UL %.0f' % D[t].ul95_linprior.median(), 'coverage %.2f' % (D[t].ul95_linprior >= D[t].truth).mean(), {k: round(float((D[t].ul95_linprior <= u).mean()), 3) for k, u in ob.items()})
        tt = [t for t in T if t]; x = np.log10([D[t].truth.iloc[0] for t in tt])
        for k, u in ob.items():
            p = np.array([(D[t].ul95_linprior <= u).mean() for t in tt]); ok = np.nonzero(p >= .05 - 1e-9)[0]; lim = float(10 ** x[ok[-1] + 1]) if len(ok) and ok[-1] < len(p) - 1 else (None if len(ok) else float(10 ** x[0]))   # None: no limit inside the grid
            out[k] = dict(bayes_flat=u, neyman=lim, accepted=float(10 ** x[ok[-1]]) if len(ok) else 0.0, p=p.tolist())
            print(k, 'Bayes %.1f' % u, 'Neyman', lim)
        out['truths'] = [float(10 ** v) for v in x]; out['n'] = [int(len(D[t])) for t in tt]; out['coverage'] = {str(t): float((D[t].ul95_linprior >= D[t].truth).mean()) for t in T}; json.dump(out, open(O / 'core_neyman.json', 'w'), indent=1)
