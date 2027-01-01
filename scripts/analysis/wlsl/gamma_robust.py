"""gamma robustness of WL+SL gNFW (measured Hernquist BCG, bcg2 machinery). python gamma_robust.py pre | fit
pre: theta_E grids (gnfw only) for variants k08 (LOS kappa 0.08), Re05, Re2, Ms03 (BCG M* +0.3 dex).  fit: tasks -> gamma_robust.json"""
import sys, warnings, json; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent)); warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, lib, bcg2, mf
from scipy.special import logsumexp
VAR = {'k08': dict(sk=0.08), 'Re05': dict(re=0.5), 'Re2': dict(re=2.0), 'Ms03': dict(dm=0.3), 'Ms025': dict(dm=0.25)}
OUTJ = lib.OUT / 'gamma_robust.json'; GD = lib.OUT / 'cache_gr'; GD.mkdir(exist_ok=True)
def _phot0(): return pd.read_csv(lib.OUT / 'bcg_phot.csv').set_index('cluster')   # original table (NOT bcg2.phot: workers keep patched state)
def pre_job(v, n):
    o = VAR[v]; f = GD / f'{mf.F(n)}__gnfw__{v}.npz'
    if f.exists(): return
    lib.SIG_K = o.get('sk', 0.04)
    def ph():
        d = _phot0().copy(); d['Re_kpc'] = d.Re_kpc * o.get('re', 1.0); d['logL_w1'] = d.logL_w1 + o.get('dm', 0.0); return d
    bcg2.phot = ph; lib.CACHE = GD / 'tmp' / v; lib.CACHE.mkdir(parents=True, exist_ok=True)
    bcg2.pre(n, 'gnfw'); (lib.CACHE / f'{mf.F(n)}__gnfw__b{lib.SLC}.npz').replace(f)
if sys.argv[1] == 'pre':
    from joblib import Parallel, delayed
    names = lib.sl_clusters(); Parallel(n_jobs=2)(delayed(pre_job)(v, n) for v in VAR for n in names)
if sys.argv[1] == 'fit':
    sys.path.insert(0, str(lib.ROOT / 'scripts' / 'analysis')); import csim; from joblib import Parallel, delayed
    names = lib.sl_clusters(); N = len(names); m = 'gnfw'; Dm = [lib.load(n, m) for n in names]; z = np.array([float(d['z']) for d in Dm])
    Lwl = np.array([lib.wl_loglike(d, d['g']) for d in Dm]); TBc = {}
    def TB(v):
        if v not in TBc: TBc[v] = [np.load((lib.CACHE / f'{mf.F(n)}__{m}__b{lib.SLC}.npz') if v == 'base' else (GD / f'{mf.F(n)}__{m}__{v}.npz'))['TH'].astype(float) for n in names]
        return TBc[v]
    def SL(v, im, smod):
        out = []
        for i in range(N):
            th, e = Dm[i]['thE'][:2]; s = np.sqrt(e ** 2 + (smod * th) ** 2)
            out.append(logsumexp(-0.5 * ((TB(v)[i][..., im, :] - th) / s) ** 2 - np.log(s), b=np.outer(bcg2.GW, bcg2.GW).ravel(), axis=-1))
        return np.array(out)
    class HFix(mf.Hier):      # c fixed to diemer19 (+delta 'a' pinned to 0), scatter free
        def per_cluster(self, th):
            d = self._d(th); wM = mf.pop_w(mf.GM, d['muM'], d['sM'])
            mc = np.exp(csim.ln_csim(mf.GM[None], self.zz[:, None], 'diemer19')) ; mm = np.log10(mc) + d['a']
            wy = mf.pop_w(self.gy[None, None], mm[..., None], d['sig'])
            ws = mf.pop_w(self.gs, d['s0'], d['ss'])
            return np.log(np.maximum(np.einsum('nmy,nmy->nm', self.E @ ws, wy) @ wM, 1e-300)) + self.mx
    base = dict(v='base', im=0, smod=0.10, drop=(), wl=False, fix=False, sub=None)
    T = {'base': {}, 'base_salp': dict(im=1), 'wl_only': dict(wl=True), 'sys2': dict(v='k08', smod=0.20), 'sys2_salp': dict(v='k08', smod=0.20, im=1),
         'Re05': dict(v='Re05'), 'Re2': dict(v='Re2'), 'Ms03': dict(v='Ms03'), 'Ms03_salp': dict(v='Ms03', im=1), 'Ms025': dict(v='Ms025'), 'fixc': dict(fix=True), 'fixc_wl': dict(fix=True, wl=True),
         'z_lo': dict(sub='lo'), 'z_hi': dict(sub='hi'), 'wl_lo': dict(sub='lo', wl=True), 'wl_hi': dict(sub='hi', wl=True)}
    for i in range(N): T[f'jk_{names[i]}'] = dict(drop=(i,))
    only = sys.argv[2:]; jobs = [(k, {**base, **o}) for k, o in T.items() if not only or any(k.startswith(x) for x in only)]
    def run(k, o, sd):
        L = Lwl if o['wl'] else Lwl + SL(o['v'], o['im'], o['smod']); idx = np.array([i for i in range(N) if i not in o['drop']])
        if o['sub']: idx = np.array([i for i in idx if (z[i] < 0.3) == (o['sub'] == 'lo')])
        h = (HFix if o['fix'] else mf.Hier)(m, z[idx], L[idx], False); h.zz = z[idx]
        if o['fix']: ia = h.names.index('a'); h.lo[ia], h.hi[ia] = -1e-3, 1e-3
        ch, lp, tau = mf.run_emcee(h, 2100 + sd, nw=40, nsteps=4000, burn=1200); ks0 = h.names.index('s0'); rh = None; f = ch.reshape(-1, ch.shape[-1]); ks, ka = h.names.index('s0'), h.names.index('a')
        s = f[:, ks]; r = dict(n=int(len(idx)), g=[float(np.percentile(s, q)) for q in (16, 50, 84)], Pgt1=float((s > 1).mean()), Pgt17=float((s > 1.7).mean()), p97=float(np.percentile(s, 97.5)),
                  corr_a=float(np.corrcoef(s, f[:, ka])[0, 1]) if not o['fix'] else None, a=[float(np.percentile(f[:, ka], q)) for q in (16, 50, 84)], sig=float(np.median(f[:, h.names.index('sig')])), ss=float(np.median(f[:, h.names.index('ss')])))
        if not o['fix']: r['c_pop'] = float(10 ** np.median(f[:, ka]))
        r['s0chain'] = ch[:, :, ks0].T.astype(np.float32); return k, r
    raw = Parallel(n_jobs=2)(delayed(run)(k, o, sd) for k, o in jobs for sd in (0, 1)); res = []
    for j in range(0, len(raw), 2):
        (k, ra), (_, rb) = raw[j], raw[j + 1]; cc = np.concatenate([ra['s0chain'], rb['s0chain']]); sm = cc.reshape(-1)
        r = dict(ra); r.pop('s0chain'); r['g'] = [float(np.percentile(sm, q)) for q in (16, 50, 84)]; r['Pgt1'] = float((sm > 1).mean()); r['rhat_s0'] = mf.split_rhat_ess(cc[:, ::10])[0]; res.append((k, r))
    old = json.load(open(OUTJ)) if OUTJ.exists() else {}; old.update(dict(res)); json.dump(old, open(OUTJ, 'w'), indent=1)
    for k, r in res: print(k, r['n'], np.round(r['g'], 2), round(r['Pgt1'], 3), r['corr_a'], round(r['rhat_s0'], 3), flush=True)
