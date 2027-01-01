"""Does the family ranking recover the truth?  Joint WL+SL+X-ray mocks (gmock: real noise, real bins, truth cells from each cluster's own posterior) with an NFW, cored-beta or Burkert
truth; all five families are fitted and compared by PSIS-LOO as for the real data.  Tests whether cored families would be rejected if the halos were cored.
python family_mock.py <nfw|beta|burkert> <rep0> <rep1>  -> family_mock_<truth>_<rep0>.csv | sum"""
import sys, glob, json, time, numpy as np, pandas as pd, acc_lib as A, mf, lib, multi_fit as MF, res_fit as R
O = A.OUTD; FIT = ('nfw', 'gnfw', 'einasto', 'beta', 'burkert')
def shape_node(m):
    """shape-grid node nearest to the real joint population mean (stored under 'gamma' for every family; nodes are the truth, so no interpolation)"""
    if m not in mf.GS: return 0
    return int(np.argmin(abs(mf.GS[m] - json.load(open(O / 'rfit_base.json'))['models'][m]['gamma'][1])))
if __name__ == '__main__':
    if sys.argv[1] == 'sum':
        real = {k: v['d_vs_gnfw'] for k, v in json.load(open(O / 'rfit_base.json'))['models'].items()}; out = {}
        for t in ('nfw', 'beta', 'burkert'):
            f = glob.glob(str(O / f'family_mock_{t}_*.csv'))
            if not f: continue
            d = pd.concat(map(pd.read_csv, f)).drop_duplicates('rep'); q = dict(n=len(d))
            for m in ('nfw', 'einasto', 'beta', 'burkert'):
                x = d[f'd_{m}']; q[m] = dict(med=float(x.median()), p5=float(x.quantile(.05)), p95=float(x.quantile(.95)), le_real=float((x <= real[m]).mean()), rejected=float(((x < -4) & (x < -2 * d[f'se_{m}'])).mean()))
            q['both_le_real'] = float(((d.d_beta <= real['beta']) & (d.d_burkert <= real['burkert'])).mean()); q['best'] = d.best.value_counts().to_dict(); q['gamma'] = [float(d.gamma.median()), float(d.gamma.std())]; q['kmax_med'] = float(d.kmax.median()); out[t] = q; print(t, json.dumps(q))
        json.dump(out, open(O / 'family_mock.json', 'w'), indent=1); sys.exit()
    import gmock
    mt, r0, r1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); inv = A.H.inventory().set_index('cluster'); ks = shape_node(mt); sh = float(mf.GS[mt][ks]) if mt in mf.GS else np.nan
    Dt = MF.Data(list(FIT)); G = gmock.Gen(Dt, mt, ks, R.arrays(Dt, inv, mt, {})); import resume; rows = [x for x in resume.rows(O / f'family_mock_{mt}_{r0}.csv') if (O / 'pointwise' / f'fam_{mt}_{int(x["rep"])}.npz').exists()]; t0 = time.time()
    for rep in resume.todo(rows, r0, r1):
        dr = G.draw(np.random.default_rng([83, sum(map(ord, mt)), rep])); el = {}; k = {}; row = dict(truth=mt, shape=sh, rep=rep)
        for m in FIT:
            L, hs = gmock.like(Dt, m, dr); h = R.HierR(m, Dt.z, L, hs); ch, lp, tau = mf.run_emcee(h, 7300 + rep, nw=24, nsteps=1200, burn=400); fl = ch.reshape(-1, ch.shape[-1]).astype(float); el[m], k[m] = mf.loo_pointwise(h, fl)[:2]
            if m == 'gnfw': row['gamma'] = float(np.median(mf.shape_mean(h.names, fl, 'gnfw')))
        for m in FIT: d = el[m] - el['gnfw']; row[f'd_{m}'] = float(d.sum()); row[f'se_{m}'] = float(np.sqrt(len(d) * d.var(ddof=1)))
        (O / 'pointwise').mkdir(exist_ok=True); np.savez_compressed(O / 'pointwise' / f'fam_{mt}_{rep}.npz', names=np.array(Dt.names), **{f'el_{m}': el[m] for m in FIT}, **{f'k_{m}': k[m] for m in FIT})      # per-cluster ELPD: influence test
        row['best'] = max(el, key=lambda m: el[m].sum()); row['kmax'] = float(max(x.max() for x in k.values())); rows.append(row)
        pd.DataFrame(rows).to_csv(O / f'family_mock_{mt}_{r0}.csv', index=False); print(mt, rep, row['best'], {m: round(row[f'd_{m}'], 1) for m in FIT}, 'g', round(row['gamma'], 2), 'k', round(row['kmax'], 2), f'{time.time() - t0:.0f}s', flush=True)
