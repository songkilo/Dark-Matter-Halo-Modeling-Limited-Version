"""SIDM limit without the assumption of an NFW halo outside r1: isothermal-Jeans core matched at r1 to any of the five families (free outer shape).
Same solver (sidm_lib), baryons, WL / SL / T(r) pipeline and priors as the baseline (sidm_pre, sidm_xray_pre, sidm_xfit); the outer shape has the population model of the main fit
(mf.Hier: truncated Gaussian, centre s0 and scatter ss).  Each outer shape node is a pipeline model of its own, 'sx<family><node>[_salp]', whose shape axis is log10 sigma/m_eff.
python sidm_env.py grid <family> <node> [i0 i1]     tables for one outer shape (per cluster; skipped if the file exists)
python sidm_env.py lnl <family>                     likelihood arrays of the real data -> cache/env_<family>.npz
python sidm_env.py fit <family> [nsteps] [nodes]    -> outputs/analysis/sidm/env/fit_<family>[_n<nodes>].json   (nodes: use only the first <nodes> outer shapes; gnfw 11 = shape grid of the main fit, 12 = one node steeper)
python sidm_env.py check                            family nfw against the stored baseline tables, cubes and likelihood
python sidm_env.py info <family>                    fraction of converged and monotonic r1 nodes
SALP=1 (environment): Salpeter BCG, as in the baseline."""
import sys, json, time, pathlib, contextlib, hashlib, inspect; HERE = pathlib.Path(__file__).resolve().parent
for p in (HERE, HERE.parent / 'wlsl_hse', HERE.parent / 'wlsl', HERE.parent / 'wlsl_multi'): sys.path.insert(0, str(p))
import numpy as np, numba as nb, sidm_lib as S, sidm_pre as SP, sidm_fit as SF, sidm_xfit as SX, acc_lib as A, res_fit as R, multi_pre as MP, multi_fit as MF, bcg2, lib, mf
from lib import P, T
FAM = {m: [None] if m in ('nfw', 'burkert') else [float(x) for x in mf.GS[m]] for m in ('nfw', 'gnfw', 'einasto', 'beta', 'burkert')}
FAM['gnfw'].append(1.95)                               # one node beyond the grid of the main fit (1.8): a steeper outer halo allows a larger sigma/m
GSS, GM = SP.GS_SIDM, mf.GM; TAG = 'salp' if A.SALP else 'base'; SUF = '_salp' if A.SALP else ''; IM = int(A.SALP)
OUT = lib.ROOT / 'outputs/analysis/sidm/env'; CAC = OUT / 'cache'; CAC.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------------ one outer shape as a pipeline model
def tup(a, rs, g): return (a, rs) if g is None else (a, rs, g)
def name_of(fam, k): return f'sx{fam}{k:02d}{SUF}'


def model(fam, k):
    """profile class of family fam with the fixed outer shape FAM[fam][k]; its own shape parameter is s = log10 sigma/m_eff"""
    base, g, nm = P.MODELS[fam], FAM[fam][k], name_of(fam, k)      # nm outside the class: k is a class attribute below
    class E(P.Model):
        name = nm; shape_range = (-2.5, 1.5); TAB = None; KEY = {}; BASE = base; G = g
        k = staticmethod(lambda s=None: base.k(g)); mt = staticmethod(lambda x, s=None: base.mt(x, g)); rho_t = staticmethod(lambda x, s=None: base.rho_t(x, g))
        @classmethod
        def sigma(cls, R_, p): return base.sigma(R_, tup(p[0], p[1], g)) + at(cls.TAB['lsm'][cls.KEY[p[0], p[1]]], cls.TAB['dS'][cls.KEY[p[0], p[1]]], p[2], float(cls.TAB['q']))
    P.MODELS[E.name] = E; mf.GS[E.name] = GSS; mf.YKIND[E.name] = mf.YKIND[fam]; return E


def gg(fam, g):
    """ln(r1/r_s) nodes: baseline nodes (0.002-3 r_s), continued with the same step. Outwards for cored and shallow profiles, whose r_-2 is larger than r_s (up to 4.5 r_c for cored beta); inwards for gNFW steeper than NFW, whose r_s is larger than r_-2"""
    d = SP.GG[1] - SP.GG[0]; lo = max(0, int(round(-np.log(2 - g) / d))) if fam == 'gnfw' else 0; hi = 8 if fam in ('beta', 'burkert') or (fam == 'gnfw' and g < 1) else 0
    return np.r_[SP.GG[0] - d * np.arange(lo, 0, -1), SP.GG, SP.GG[-1] + d * np.arange(1, hi + 1)]


def at(sm, D, s, q):
    """core correction D [r1 nodes, radii] at s; sm: log10 sigma/m_eff of the r1 nodes. Below the first node the correction scales as (sigma/m)^q. Equal neighbours in sm: the outermost one is used (np.interp)"""
    if s <= sm[0]: return D[0].astype(float) * 10 ** (q * (s - sm[0]))
    t = np.interp(s, sm, np.arange(len(sm))); i = int(t); f = t - i; return D[i].astype(float) if i >= len(sm) - 1 else (1 - f) * D[i].astype(float) + f * D[i + 1].astype(float)


def slope_in(fam, g):
    """logarithmic slope of the outer profile at the innermost r1 node (NFW, gNFW: asymptotic slope)"""
    if fam == 'nfw': return 1.0
    if fam == 'gnfw': return g
    x = np.exp(SP.GG[0]) * np.array([0.99, 1.01]); r = P.MODELS[fam].rho_t(x, g); return float(max(-np.log(r[1] / r[0]) / np.log(x[1] / x[0]), 1e-6))


@contextlib.contextmanager
def envelope(fam, g):
    """the solver of sidm_lib with the outer profile (fam, g) instead of NFW"""
    b, o = P.MODELS[fam], (S.nfw_rho, S.nfw_m)
    S.nfw_rho, S.nfw_m = (lambda r, a, rs: b.rho(r, tup(a, rs, g))), (lambda r, a, rs: b.mass3d(r, tup(a, rs, g)))
    try: yield
    finally: S.nfw_rho, S.nfw_m = o


def halos(fam, g, z):
    """native parameters [nM, ny, 2] on the grid of the family"""
    b = P.MODELS[fam]; r200 = lambda M: (3 * 10 ** M / (4 * np.pi * 200 * P.rho_crit(z))) ** (1 / 3); yk = mf.YKIND[fam]
    return np.array([[P.from_M200_c(b, M, 10 ** y if yk == 'c' else r200(M) / (10 ** y * b.k(g)), g, z)[:2] for y in mf.GY[yk]] for M in GM])


def table(name, fam, k):
    """core corrections of one cluster: lsm [nM, ny, r1], dS [.., RG] (projected), dM [.., r of T(r)] (3D mass), ok"""
    g = FAM[fam][k]; GG = gg(fam, g); cl = mf.load_cluster(name); bar = SP.baryons(name, cl, TAG); ps = halos(fam, g, cl.z); sh = ps.shape[:2]; a, rs = ps[..., 0].ravel(), ps[..., 1].ravel(); B, ng = a.size, len(GG)
    rx = A.build(A.prof(A.load(), A.MAP[name], 0.05, 1.0))['r'] if name in A.MAP else np.zeros(0)
    lsm = np.zeros((B, ng)); ok = np.zeros((B, ng), bool); dS = np.zeros((B, ng, len(T.RG)), np.float32); dM = np.zeros((B, ng, len(rx))); guess = None; todo = np.ones(B, bool)
    with envelope(fam, g):
        for j, x in enumerate(GG):
            r1 = rs * np.exp(x)
            if todo.all(): u, v, cv = S.solve_match(a, rs, r1, bar, guess)
            else:
                (u, v), cv = guess.copy(), np.zeros(B, bool)
                if todo.any(): u[todo], v[todo], cv[todo] = S.solve_match(a[todo], rs[todo], r1[todo], bar, guess[:, todo])
            if fam != 'nfw': todo &= cv | ~ok[:, :j].any(1)      # no solution any more: the larger r1 are not tried (NFW: as in the baseline)
            guess = np.array([u, v]); ok[:, j] = cv; lsm[:, j] = np.log10(S.sigma_m_eff(a, rs, r1, v))
            tab = S._integrate(u, v, r1, bar, store=True)[2]; Mt = S._integrate.Mtab
            for b in np.nonzero(cv)[0]:
                dS[b, j] = S.delta_sigma(T.RG, a[b], rs[b], r1[b], tab[:, b]); i = rx < r1[b]
                if i.any(): lr = np.linspace(np.log(min(2e-4, 0.02 * r1[b])), np.log(r1[b]), len(Mt)); dM[b, j, i] = np.interp(np.log(rx[i]), lr, Mt[:, b]) - S.nfw_m(rx[i], a[b], rs[b])
    s_in = slope_in(fam, g); q = min((3 - s_in) / s_in, 60.0); raw = np.where(ok, lsm, np.inf); lsm = np.minimum.accumulate(raw[:, ::-1], axis=1)[:, ::-1].copy(); mono = (raw <= lsm + 1e-9) | ~ok      # several r1 with Gamma t = 1: the outermost one
    for b in range(B):                                    # unconverged nodes. Tail: last converged correction (as sidm_pre.build); start: scaling of `at` below the first converged node; between: previous node
        good = np.nonzero(ok[b])[0]
        if len(good) == 0: dS[b] = 0; dM[b] = 0; lsm[b] = np.linspace(-9, -8, ng); continue
        j = good[-1]
        for i in range(j + 1, ng): dS[b, i] = dS[b, j]; dM[b, i] = dM[b, j]; lsm[b, i] = lsm[b, j] + 1e-3 * (i - j)
        n0 = good[0]
        for i in range(n0): w = 10 ** (-0.1 * q * (n0 - i)); lsm[b, i] = lsm[b, n0] - 0.1 * (n0 - i); dS[b, i] = dS[b, n0] * w; dM[b, i] = dM[b, n0] * w
        for i in range(n0 + 1, j):
            if not ok[b, i]: dS[b, i] = dS[b, i - 1]; dM[b, i] = dM[b, i - 1]
    f = lambda x: x.reshape(sh + x.shape[1:])
    return dict(lsm=f(lsm), dS=f(dS), dM=f(dM), ok=f(ok), mono=f(mono), rx=rx, par=ps, q=q)


def version():
    """code that determines the tables; a marker written by another version does not count"""
    return hashlib.md5((''.join(inspect.getsource(f) for f in (model, gg, at, slope_in, envelope, halos, table, grid)) + open(S.__file__, encoding='utf8').read()).encode()).hexdigest()
def is_done(f): return f.exists() and f.read_text() == version()


def grid(name, fam, k):
    """all pipeline tables of one cluster and one outer shape"""
    nm = name_of(fam, k); done = CAC / f'{mf.F(name)}__{nm}.ok'
    if is_done(done): return
    done.unlink(missing_ok=True)
    E = model(fam, k); t = table(name, fam, k); E.TAB = t; E.KEY = {(t['par'][i, j, 0], t['par'][i, j, 1]): (i, j) for i in range(len(GM)) for j in range(t['par'].shape[1])}
    (MP.CAC / f'{mf.F(name)}__{nm}__m.npz').unlink(missing_ok=True)                         # left over from an interrupted run
    lib.precompute(name, nm); d = np.load(lib.CACHE / f'{mf.F(name)}__{nm}.npz')['PR']; assert np.isfinite(d).all(), f'{name} {nm}: undefined cells'      # lib.precompute skips a cell after any error
    bcg2.pre(name, nm); rec = [v for v in json.load(open(MP.OUTD / 'kdata.json')).values() if v['name'] == name]
    if rec: MP.pre(name, nm, np.array(rec[0]['R_kpc']) / 1000.)
    if name in A.MAP:                                     # T(r) cube as sidm_xray_pre.build
        p = A.prof(A.load(), A.MAP[name], 0.05, 1.0); D = A.build(p); mb = A.baryons(name, p, D); r = D['r']; ny = t['par'].shape[1]; M = np.full((len(GM), ny, len(GSS), len(r)), np.nan)
        for i in range(len(GM)):
            for j in range(ny):
                m = P.MODELS[fam].mass3d(r, tup(*t['par'][i, j], FAM[fam][k]))
                if np.all(np.isfinite(m)) and np.all(m > 0): M[i, j] = m + mb + np.array([at(t['lsm'][i, j], t['dM'][i, j], s, float(t['q'])) for s in GSS])
        np.savez_compressed(A.CAC / f'{mf.F(name)}__{nm}__res.npz', G=np.einsum('ijkb,cb->ijkc', M, D['Mat']).astype(np.float32), r=r)
    np.savez_compressed(CAC / f'{mf.F(name)}__{nm}__tab.npz', **{x: t[x] for x in ('lsm', 'ok', 'mono', 'par', 'q')}); done.write_text(version())


# ------------------------------------------------------------------ likelihood arrays and hierarchical model
def lnl(fam, data=None):
    """L [N, nM, ny, outer shape, s] (WL + SL) and the quadratic forms Q [3, ..] of T(r); data: list per cluster (g_t, SL data, T data or None) of a mock, None = real data"""
    Ls, Qs = [], []; inv = A.H.inventory().set_index('cluster')
    for k in range(len(FAM[fam])):
        nm = name_of(fam, k); model(fam, k); assert all(is_done(CAC / f'{mf.F(n)}__{nm}.ok') for n in lib.sl_clusters()), f'tables of {nm} missing or incomplete'
        Dt = MF.Data([nm])
        if data is None: L = Dt.C(nm, IM); hs = R.arrays(Dt, inv, nm, {})
        else: import gmock; assert not A.SALP, 'gmock uses the Chabrier BCG'; L, hs = gmock.like(Dt, nm, data); gmock._G.clear()
        Ls.append(L); Qs.append(hs['Q'])
    return dict(L=np.stack(Ls, 3).astype(float), Q=np.stack(Qs, 4), c0=hs['c0'], on=hs['on'], z=Dt.z)


@nb.njit(cache=True, fastmath=False)
def _cl(lE0, lE1, q0, q1, w, lW, f, lgw, xr):
    """log sum_cells W E(s) [sum_k gw_k exp(-(Q0 - 2 f_k Q1 + f_k^2 Q2)/2)]; ln E and Q linear between the s nodes (weight w)"""
    n = lW.size; ll = np.empty(n); mx = -np.inf
    for i in range(n):
        v = (1 - w) * lE0[i] + w * lE1[i] + lW[i]
        if xr:
            a, b, c = (1 - w) * q0[0, i] + w * q1[0, i], (1 - w) * q0[1, i] + w * q1[1, i], (1 - w) * q0[2, i] + w * q1[2, i]; m = -np.inf
            for k in range(f.size): m = max(m, -0.5 * (a - 2 * f[k] * b + f[k] * f[k] * c) + lgw[k])
            t = 0.0
            for k in range(f.size): t += np.exp(-0.5 * (a - 2 * f[k] * b + f[k] * f[k] * c) + lgw[k] - m)
            v += m + np.log(t)
        ll[i] = v if np.isfinite(v) else -np.inf
        if ll[i] > mx: mx = ll[i]
    if mx == -np.inf: return -np.inf
    t = 0.0
    for i in range(n): t += np.exp(ll[i] - mx)
    return mx + np.log(t)


class HE:
    """population of (M200, c or r_c, outer shape), global sigma/m and hydrostatic factor. Priors: sidm_xfit.HSX; outer shape: mf.Hier"""
    def __init__(self, fam, d, bmean=0.2, bsd=0.1, nk=None):
        L, Q = d['L'][:, :, :, :nk], d['Q'][:, :, :, :, :nk]; self.fam, self.N, self.gy, self.bmean, self.bsd, self.c0, self.on = fam, len(L), mf.GY[mf.YKIND[fam]], bmean, bsd, d['c0'], d['on']; self.gs = None if FAM[fam][0] is None else np.array(FAM[fam][:nk])
        sp = [('muM', 13.8, 15.6), ('sM', 0.05, 1.0), ('a', self.gy[0] + 0.15, self.gy[-1] - 0.15), ('sig', 0.04, 0.8)]
        if self.gs is not None: sp += [('s0', self.gs[0], self.gs[-1]), ('ss', self.gs[1] - self.gs[0], 0.6 * (self.gs[-1] - self.gs[0]))]
        sp += [('ls', SF.LS_LO, SF.LS_HI), ('b0', -0.3, 0.7), ('sigb', 0.01, 0.8)]; self.names = [x[0] for x in sp]; self.lo, self.hi = (np.array([x[i] for x in sp]) for i in (1, 2)); self.k = len(sp)
        self.mx = L.reshape(self.N, -1).max(1); self.c = []
        for n in range(self.N):
            l = np.maximum(np.where(np.isfinite(L[n]), L[n], -np.inf) - self.mx[n], -700.0); ok = l.max(-1) > np.log(1e-6 if self.on[n] else 1e-14); ix = np.nonzero(ok)
            q = np.where(np.isfinite(Q[:, n]), Q[:, n], np.nan)[(slice(None),) + ix] if self.on[n] else np.zeros((3, len(ix[0]), l.shape[-1])); self.c.append((ix, [np.ascontiguousarray(l[ix][:, j]) for j in range(l.shape[-1])], [np.ascontiguousarray(q[..., j]) for j in range(l.shape[-1])]))
    def _d(self, th): return dict(zip(self.names, th))
    def per_cluster(self, th):
        d = self._d(th); lg = lambda w: np.log(np.maximum(w, 1e-300)); wM, wy = lg(mf.pop_w(GM, d['muM'], d['sM'])), lg(mf.pop_w(self.gy, d['a'], d['sig'])); ws = np.zeros(1) if self.gs is None else lg(mf.pop_w(self.gs, d['s0'], d['ss']))
        u = (min(max(d['ls'], GSS[0]), GSS[-1] - 1e-9) - GSS[0]) / (GSS[1] - GSS[0]); j = min(int(u), len(GSS) - 2); f = np.clip(np.exp(np.log(1 - d['b0']) + d['sigb'] * R.GH), 0.05, 1.6); out = np.empty(self.N)
        for n, (ix, l, q) in enumerate(self.c): out[n] = _cl(l[j], l[j + 1], q[j], q[j + 1], u - j, wM[ix[0]] + wy[ix[1]] + ws[ix[2]], f, R.LGW, bool(self.on[n])) + self.mx[n] + self.c0[n]
        return out
    def lp(self, th):
        if np.any(th < self.lo) or np.any(th > self.hi): return -np.inf
        d = self._d(th); pr = -0.5 * ((d['muM'] - 14.9) / 0.5) ** 2 - 0.5 * (d['sM'] / 0.5) ** 2 - 0.5 * (d['sig'] / 0.3) ** 2 - 0.5 * ((d['b0'] - self.bmean) / self.bsd) ** 2 - 0.5 * (d['sigb'] / 0.2) ** 2
        if self.gs is not None: pr -= 0.5 * (d['ss'] / (0.5 * (self.gs[-1] - self.gs[0]))) ** 2
        l = self.per_cluster(th).sum(); return float(l + pr) if np.isfinite(l) else -np.inf


def shape_mean(names, flat, x):
    """population mean of the outer shape (as mf.shape_mean)"""
    a, s = (np.asarray(flat[:, names.index(n)], float)[:, None] for n in ('s0', 'ss')); return mf.pop_w(x[None], a, s) @ x


def summary(flat, h):
    r = SF.summ(flat, h.names); q = lambda v: [float(np.percentile(v, p)) for p in (16, 50, 84)]
    if h.gs is not None: r['shape'] = q(shape_mean(h.names, flat, h.gs)); r['s0'] = q(flat[:, h.names.index('s0')]); r['ss'] = q(flat[:, h.names.index('ss')])
    ls = flat[:, h.names.index('ls')]; r['ls_bins'] = [round(x, 2) for x in np.linspace(SF.LS_LO, SF.LS_HI, 10)]; r['ls_density'] = (np.histogram(ls, np.linspace(SF.LS_LO, SF.LS_HI, 10))[0] / len(ls) * 9).tolist()      # flat prior in ls: proportional to the marginal likelihood; 1 = prior
    return r


def load(fam): d = np.load(CAC / f'env_{fam}{SUF}.npz'); return {k: d[k] for k in d.files}


def fit(fam, ns=4000, nk=None):
    t0 = time.time(); h = HE(fam, load(fam), nk=nk); ch, tau = [], []
    for sd in range(2): c, _, t = mf.run_emcee(h, 6100 + sd, nw=40, nsteps=ns, burn=int(ns * 0.35)); ch.append(c.astype(float)); tau.append(t)
    cv = mf.convergence(ch, h.names, tau); flat = np.concatenate([c.reshape(-1, c.shape[-1]) for c in ch]); el, pk, _ = mf.loo_pointwise(h, flat, ndraw=600)
    out = dict(family=fam, tag=TAG, nodes=None if h.gs is None else h.gs.tolist(), n=h.N, nx=int(h.on.sum()), secs=time.time() - t0, rhat_max=float(cv.rhat.max()), ess_min=float(cv.ess_bulk.min()), kmax=float(pk.max()), elpd=float(el.sum()), pointwise=el.tolist(), names=h.names, median=np.median(flat, 0).tolist(), **summary(flat, h))
    json.dump(out, open(OUT / f'fit_{fam}{"" if nk is None else f"_n{nk}"}{SUF}.json', 'w'), indent=1); print({k: v for k, v in out.items() if k not in ('pointwise', 'names', 'median')}, flush=True); assert out['rhat_max'] < 1.05, 'not converged: more steps needed'


# ------------------------------------------------------------------ regression test: family nfw = baseline
def check():
    old = 'sidm' + SUF; nm = name_of('nfw', 0); names = [n for n in lib.sl_clusters() if is_done(CAC / f'{mf.F(n)}__{nm}.ok')]; assert len(names) == 20, 'run: grid nfw 0'
    d = lambda a, b: float(np.nanmax(np.abs(a - b) / np.maximum(np.nanmax(np.abs(b)), 1e-30)))
    for n in names:
        a, b = (np.load(lib.CACHE / f'{mf.F(n)}__{x}.npz') for x in (nm, old)); e = dict(PR=d(a['PR'], b['PR'])); a, b = (np.load(lib.CACHE / f'{mf.F(n)}__{x}__b{lib.SLC}.npz')['TH'] for x in (nm, old)); e['thE'] = d(a, b); f = [MP.CAC / f'{mf.F(n)}__{x}__m.npz' for x in (nm, old)]
        if f[1].exists(): a, b = (np.load(x)['TH'] for x in f); e['SL'] = d(a, b)
        if n in A.MAP: a, b = (np.load(A.CAC / f'{mf.F(n)}__{x}__res.npz')['G'] for x in (nm, 'sidm')); e['T'] = d(a, b)
        print(n, {k: f'{v:.1e}' for k, v in e.items()}); assert max(e.values()) < 1e-3, n
    Dt = SF.SData(old); hs = SX.sidm_arrays(Dt, A.H.inventory().set_index('cluster'), {}); h0 = SX.HSX(Dt.z, Dt.C(old, IM), hs, None, 'free'); h1 = HE('nfw', lnl('nfw')); assert h0.names == h1.names[:4] + h1.names[4:]
    rng = np.random.default_rng(0); th = h0.lo + (h0.hi - h0.lo) * rng.uniform(.25, .75, (40, h0.k)); D = np.array([h1.per_cluster(t) - h0.per_cluster(t) for t in th]); print('per-cluster ln L, new - stored: max |d| = %.1e' % np.abs(D).max(), 'sum: %.1e' % np.abs(D.sum(1)).max()); assert np.abs(D).max() < 0.02


def info(fam):
    for k, g in enumerate(FAM[fam]):
        t = [np.load(CAC / f'{mf.F(n)}__{name_of(fam, k)}__tab.npz') for n in lib.sl_clusters()]; f = lambda x: np.mean([x(v) for v in t])
        print(fam, g, 'converged %.3f' % f(lambda v: v['ok'].mean()), 'monotonic %.3f' % f(lambda v: v['mono'].mean()), 'log s of first / last node: median %.2f / %.2f' % (np.median([v['lsm'][..., 0] for v in t]), np.median([v['lsm'][..., -1] for v in t])), 'q %.2f' % float(t[0]['q']), 'last node < log 5: %.2f' % f(lambda v: (v['lsm'][..., -1] < SF.LS_HI).mean()), 'first node > -2: %.2f' % f(lambda v: (v['lsm'][..., 0] > SF.LS_LO).mean()))


if __name__ == '__main__':
    c = sys.argv[1]
    if c == 'grid':
        nn = lib.sl_clusters(); i0, i1 = (int(sys.argv[4]), int(sys.argv[5])) if len(sys.argv) > 5 else (0, len(nn))
        for n in nn[i0:i1]: t = time.time(); grid(n, sys.argv[2], int(sys.argv[3])); print(n, sys.argv[2], sys.argv[3], f'{time.time() - t:.0f}s', flush=True)
    elif c == 'lnl': np.savez_compressed(CAC / f'env_{sys.argv[2]}{SUF}.npz', **lnl(sys.argv[2])); print('lnl', sys.argv[2])
    elif c == 'fit': fit(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4000, int(sys.argv[4]) if len(sys.argv) > 4 else None)
    elif c == 'check': check()
    elif c == 'info': info(sys.argv[2])
    else: sys.exit(__doc__)
