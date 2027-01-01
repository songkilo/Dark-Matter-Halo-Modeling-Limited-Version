"""Real-data hierarchical SIDM fit. python run_real.py <variant> [nsteps]
variants: base | d19 | age3 | age10 | agez | salp (lensing BCG Salpeter, Jeans baryons Chabrier) | salpS (Salp in Jeans too) | nobar (DM-only Jeans) | relaxed | merger | rmin30 | thE | d19_age3 ... (tokens joined by _)
-> outputs/analysis/sidm/real_<variant>.json (+ cache/ls_<variant>.npy chain)"""
import sys, json, time; import sidm_fit as SF
import numpy as np, lib, mf
RELAXED = ['Abell 383', 'Abell 963', 'Abell 1201', 'A2390', 'Abell 1689', 'MACSJ 1206', 'MACSJ1423.8+2404']
MERGER = ['Abell2744', 'Abell 370', 'MACSJ0717', 'MACS J0416.1-2403', 'MACSJ1149', 'A2218', 'Abell0773', 'Abell868', 'A209', 'MACSJ0647b']
def run(variant, nsteps=4000, nseed=2, seeds0=0):
    toks = variant.split('_'); nm = 'sidm'; im = 0; prior = 'free'; age = 5.0; kw = {}; subset = None
    for t in toks:
        if t == 'd19': prior = 'd19'
        elif t.startswith('age') and t[3:].replace('.', '').isdigit(): age = float(t[3:])
        elif t == 'agez': age = 'z'
        elif t == 'salp': im = 1
        elif t == 'salpS': nm = 'sidm_salp'; im = 1
        elif t == 'nobar': nm = 'sidm_nobar'
        elif t == 'rmin30': kw['rmin'] = 30.
        elif t == 'thE': kw['thE_only'] = True
        elif t in ('relaxed', 'merger'): subset = t
    Dt = SF.SData(nm); z = Dt.z; names = Dt.names
    L = Dt.C(nm, im, **kw); dlt = SF.age_shift(z, age); idx = np.arange(Dt.N)
    if subset:
        pick = [i for i, n in enumerate(names) if (n in RELAXED if subset == 'relaxed' else n in MERGER)]; idx = np.array(pick); print(subset, [names[i] for i in idx], flush=True)
    h = SF.HS(z[idx], L[idx], dlt[idx], prior); t0 = time.time(); chains, taus = [], []
    for sd in range(seeds0, seeds0 + nseed): ch, tau = SF.fit(h, 4100 + sd, nw=40, nsteps=nsteps, burn=int(nsteps * 0.35)); chains.append(ch.astype(float)); taus.append(tau)
    cv = mf.convergence(chains, h.names, taus); flat = np.concatenate([c.reshape(-1, c.shape[-1]) for c in chains]); el, pk, p = mf.loo_pointwise(h, flat, ndraw=800)
    out = dict(variant=variant, n=len(idx), clusters=[names[i] for i in idx], secs=time.time() - t0, rhat_max=float(cv.rhat.max()), ess_min=float(cv.ess_bulk.min()), kmax=float(pk.max()), elpd=float(el.sum()))
    out.update(SF.summ(flat, h.names)); out['P_ls_gt_m1']=float((flat[:, h.names.index('ls')] > -1).mean())
    for nme in ('muM', 'a', 'sig'): out[nme] = [float(np.percentile(flat[:, h.names.index(nme)], q)) for q in (16, 50, 84)]
    if not subset and nm == 'sidm' or True:
        cmp = {}
        tag = 'cm16' if prior == 'd19' else 'free'
        if not subset and im == 0 and not kw and (SF.MF.CAC / f'cm_{tag}_nfw_el.npy').exists():
            for m in lib.MODELS:
                e2 = np.load(SF.MF.CAC / f'cm_{tag}_{m}_el.npy'); d = el - e2; cmp[m] = [float(d.sum()), float(np.sqrt(len(d) * d.var(ddof=1)))]
        out['dELPD_sidm_minus'] = cmp
    out['pareto_k_per_cluster'] = [float(x) for x in pk]
    json.dump(out, open(SF.OUTD / f'real_{variant}.json', 'w'), indent=1); np.save(SF.OUTD / 'cache' / f'ls_{variant}.npy', flat[:, h.names.index('ls')][::5].astype(np.float32)); print(variant, {k: v for k, v in out.items() if k not in ('pareto_k_per_cluster', 'clusters')}, flush=True)
if __name__ == '__main__': run(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 4000)
