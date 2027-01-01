"""Task 1: DMO-equivalent convention check. Rescale DM density by 1/(1-fb): r200' from mean enclosed density of rescaled profile = 200 rho_crit,
r_-2 unchanged, c' = r200'/r_-2, M' = M(<r200')/(1-fb) of the rescaled profile; evaluate c_sim at M'. Read-only import of real_run / mockdm.
usage: MR_MPRIOR=pop|lit python dmo_convention.py [fbfac]"""
import os, sys, json
MPR = os.environ.get('MR_MPRIOR', 'pop'); os.environ['MR_MPRIOR'] = MPR
FBF = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np, pandas as pd
from scipy.special import logsumexp
import real_run as R
MD, H, MM, mf, MPRI, csim = R.MD, R.H, R.MM, R.mf, R.mprior if hasattr(R, 'mprior') else None, R.csim
import mprior as MPRI
import profiles as P, config
OUT = R.OUT.parent.parent / 'outputs' / 'analysis' / 'checks'; OUT.mkdir(parents=True, exist_ok=True)
FB = config.COSMO.Ob0 / config.COSMO.Om0 * FBF; LN10 = R.LN10
MOD = {'nfw': P.NFW, 'gnfw': P.GNFW, 'beta': P.Beta, 'einasto': P.Einasto, 'burkert': P.Burkert}


def lnu_grid(model, s, xs):
    """ln(r'/r200) for x200 grid xs (r200/r_s): solve g(x') = (1-fb) g(x200), g = 3 mt(x)/x^3 (vectorised bisection in ln x)."""
    mod = MOD[model]; g = lambda x: 3 * mod.mt(x, s) / x ** 3
    tgt = (1 - FB) * g(xs); lo = np.log(xs); hi = lo + 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi); up = g(np.exp(mid)) > tgt        # g decreasing in x: still above target -> go larger
        lo = np.where(up, mid, lo); hi = np.where(up, hi, mid)
    return 0.5 * (lo + hi) - np.log(xs)


def build_ps_shape(L, model, z, lit, mp):
    """as real_run.build_ps but keeps shape per node (no marginalisation): returns M,lnc,w,logZ,sh."""
    N = len(z); yk = mf.YKIND[model]; gy = mf.GY[yk]; gs = mf.GS.get(model, np.array([np.nan])); ns = len(gs); out = dict(M=[], lnc=[], w=[], sh=[], lo=[]); LZ = []
    for i in range(N):
        ll = np.where(np.isfinite(L[i]), L[i], -1e30)
        if mp == 'lit': ll = ll - 0.5 * ((mf.GM[:, None, None] - lit[i]) / 0.3) ** 2
        ll = ll - np.log(ns); LZ.append(logsumexp(ll) - np.log(len(mf.GM) * len(gy)))
        w = np.exp(ll - ll.max()); w /= w.sum()                                     # [nM,ny,ns]
        keep = w > 1e-7 * w.max(); iM, iy, isn = np.nonzero(keep); wk = w[keep]; wk /= wk.sum()
        sm = R.SUBM[:, None]; sc = (R.SUBF * R.STEP[yk])[None, :]
        M = (mf.GM[iM][:, None, None] + sm[None] + 0 * sc[None]); yy = (gy[iy][:, None, None] + sc[None] + 0 * sm[None]); sh = np.broadcast_to(gs[isn][:, None, None], M.shape)
        if yk == 'c': lnc = yy * LN10
        else: lnc = np.log(R.r200(M, z[i])) - yy * LN10 - 0.5 * np.log(2 / (3 * sh - 2))
        lo, W = R.c_edge(yk, lnc, yy); out['lo'].append(lo.ravel()); out['M'].append(M.ravel()); out['lnc'].append(lnc.ravel()); out['sh'].append(sh.ravel()); out['w'].append(np.broadcast_to(wk[:, None, None] / 8, M.shape).ravel())
    r = {k: v for k, v in out.items()}; r['logZ'] = np.array(LZ); r['W'] = np.full(N, W); return r     # ragged lists
 

def pad(ps):
    n = max(len(a) for a in ps['M']); N = len(ps['M']); o = {}
    for k in ('M', 'lnc', 'sh', 'lo'): o[k] = np.array([np.pad(a, (0, n - len(a)), constant_values=a[0]) for a in ps[k]])
    o['w'] = np.array([np.pad(a, (0, n - len(a))) for a in ps['w']]); o['logZ'] = ps['logZ']; o['W'] = ps['W']; return o


def dmo(ps, model, z):
    M, lnc, sh = ps['M'].copy(), ps['lnc'].copy(), ps['sh']; k = MOD[model].k
    for i in range(len(M)):
        if model in ('nfw', 'burkert'): kk = float(k()) ; ss = None
        usv = [np.nan] if model in ('nfw', 'burkert') else np.unique(sh[i]); ln2 = np.zeros(M.shape[1])
        for s in usv:
            m = np.ones(M.shape[1], bool) if model in ('nfw', 'burkert') else sh[i] == s; kk = float(k(s)) if model in ('gnfw', 'beta') else float(k(s)) if model == 'einasto' else float(k())
            xs = np.exp(lnc[i][m]) * kk; xg = np.linspace(np.log(xs.min() * .98), np.log(xs.max() * 1.02), 40); sv = None if model in ('nfw', 'burkert') else float(s)
            lg = lnu_grid(model, sv, np.exp(xg)); ln2[m] = np.interp(np.log(xs), xg, lg)
        M[i] = M[i] + 3 * ln2 / LN10; lnc[i] = lnc[i] + ln2
    return dict(ps, M=M, lnc=lnc, lo=ps['lo'] + lnc - ps['lnc'])      # the grid edge moves with c


def main():
    d = np.load(mf.OUT / 'cubes_main.npz', allow_pickle=True); cu = d['cubes'].item(); z = np.asarray(d['z']); names = [str(n) for n in d['names']]; DROP = [x for x in os.environ.get('MR_DROP', '').split(',') if x]      # as real_run.py: MR_DROP=Cosmos MR_DROPTAG=nocosmos -> 51 clusters
    if DROP: keep = np.array([n not in DROP for n in names]); z = z[keep]; names = [n for n, k in zip(names, keep) if k]; cu = {m: dict(L=cu[m]['L'][keep]) for m in cu}
    N = len(z); lit = R.lit_masses(names)
    mw = MM.mainfit_weights('weight')
    if DROP: wd = pd.read_csv(mf.OUT / f"drop_{os.environ['MR_DROPTAG']}" / 'loo_weights.csv'); mw = dict(zip(wd.model, wd.weight / wd.weight.sum()))
    Wst = np.array([mw[m] for m in R.MODELS]); res = []; pdfs = {}; shifts = {}
    for m in R.MODELS:
        ps = pad(build_ps_shape(cu[m]['L'], m, z, lit, 'lit' if MPR == 'lit' else 'flat'))
        if MPR == 'pop': mu, s = MPRI.eb_fit(ps); ps = dict(MPRI.reweight(ps, mu, s), sh=ps['sh'])
        ps2 = dmo(ps, m, z); ps0 = ps
        dl = (ps2['lnc'] - ps['lnc']); shifts[m] = float((dl * ps['w']).sum() / ps['w'].sum() * 1.0)
        for tag, p in (('base', ps0), ('dmo', ps2)):
            h = H.resid_hist(p, z, 'diemer19'); f = H.fit_groups(h, np.zeros(N, int)); pdfs[(tag, m)] = f['pg'][0]; x = f['mus']
        print(m, 'mean dln c (c\'/c)', round(shifts[m], 4), flush=True)
    for tag in ('base', 'dmo'):
        for m in R.MODELS: pdfs[(tag, 'stack')] = pdfs.get((tag, 'stack'), 0) + Wst[R.MODELS.index(m)] * pdfs[(tag, m)]
    for tag in ('base', 'dmo'):
        for m in R.MODELS + ['stack']:
            for sel in (0, 1):
                p = pdfs[(tag, m)]; p = H.conv_prior(p, x, [R.SEL_MU], [R.SEL_SD]) if sel else p; s = H.summ(p, x)
                res.append(dict(prior=MPR, fbfac=FBF, conv=tag, model=m, sel=sel, mean=s['mean'], sd=s['sd'], lo95=s['lo95'], hi95=s['hi95'], dlnc_mean=shifts.get(m, np.nan)))
    pd.DataFrame(res).to_csv(OUT / f'dmo_{MPR}_fb{FBF:g}{"_drop" + os.environ["MR_DROPTAG"] if DROP else ""}.csv', index=False)
    r = pd.DataFrame(res); print(r.pivot_table(index=['model', 'sel'], columns='conv', values='mean').round(3).to_string()); print(r[r.model == 'stack'].round(3).to_string())


if __name__ == '__main__': main()
