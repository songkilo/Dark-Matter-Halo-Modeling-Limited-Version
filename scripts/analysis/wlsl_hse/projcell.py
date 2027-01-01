"""Self-consistent projection of the ACCEPT temperatures: rho = T_proj(annulus)/T_3D(r) computed for EVERY grid cell of EVERY DM family (robustness/projT.py used one fixed NFW halo per cluster).
Model in data space: T_i = rho_i(cell) (v_i T_out + f G_i(cell)). Weights n^2 T^-0.75 (spec, Mazzotta+04) or n^2 T^0.5 (ew); 3D gas density = ACCEPT, extrapolated as in projT; f = 0.85 inside rho only; BCG stars included.
python projcell.py cubes <spec|ew> <k> <n>   build rho cubes for clusters k::n       -> cache/<cluster>__<model>__rho_<mode>.npz
python projcell.py check                     fixed rho through the new likelihood vs the direct data/rho route, and cell rho vs projT
python projcell.py fit <spec|ew> <model>     joint fit, 2 chains, pointwise LOO -> rfit_projcell_<mode>_<model>.json"""
import sys, json, time, numpy as np, acc_lib as A, mf, lib, res_fit as R, multi_fit as MF, hse_fit as F, hse_mass as HM, bcg2
from lib import P
RG = np.geomspace(0.005, 5.0, 700); LR = np.log(RG); NL, NS = 260, 5   # radial grid for M and P; line-of-sight nodes; sub-radii per annulus
def tz_w(x): w = np.zeros(len(x)); d = np.diff(x); w[:-1] += d / 2; w[1:] += d / 2; return w
def geom(name, acc, d):
    p = A.prof(d, acc, 0.05, 1.0); pa = d[(d.Name == acc) & (d.nel > 0)].sort_values('Rin'); lr, ln = np.log(0.5 * (pa.Rin + pa.Rout).values), np.log(pa.nel.values)
    so = np.clip(np.polyfit(lr[-4:], ln[-4:], 1)[0], -4.5, -1.5); si = np.clip(np.polyfit(lr[:3], ln[:3], 1)[0], -1.5, 0.0)
    lnn = lambda x: np.where(x < lr[0], ln[0] + si * (x - lr[0]), np.where(x > lr[-1], ln[-1] + so * (x - lr[-1]), np.interp(x, lr, ln)))
    cl = mf.load_cluster(name); lm, a, _, _ = bcg2.setup(name, cl); n = np.exp(lnn(LR)); mg = np.interp(RG, *cl.gas_m3)      # same gas mass as acc_lib.baryons; ACCEPT n_e = shape and weights only
    return p, lnn, n, mg, 10 ** (lm + (bcg2.DSAL if A.SALP else 0.0)) * RG ** 2 / (RG + a) ** 2
def rho_cells(Mdm, p, lnn, n, mb, mode, f=0.85):
    """Mdm [cells, RG] -> rho [cells, nb]. The pressure P = n_g T (smooth) is interpolated and divided by the exact n_g at each node, because the ACCEPT n_e profiles are jagged"""
    ng = A.NG_NE * n; it = ng * (Mdm + mb) / (A.H.K_HSE * RG); c = np.concatenate([np.zeros((len(Mdm), 1)), np.cumsum(0.5 * (it[:, 1:] + it[:, :-1]) * np.diff(LR), 1)], 1); Pg = ng[-1] * 0.5 * np.average(p.Tx.values[-3:]) + f * (c[:, -1:] - c)
    def nod(x): j = np.clip(np.searchsorted(LR, x) - 1, 0, len(LR) - 2); return j, np.clip((x - LR[j]) / (LR[j + 1] - LR[j]), 0, 1)
    rin, rout = p.Rin.values, p.Rout.values; nb = len(rin); x = rin[:, None] + (np.arange(NS) + 0.5) / NS * (rout - rin)[:, None]; el = np.geomspace(2e-3, 5.0, NL)
    rl = np.log(np.sqrt(x[..., None] ** 2 + el ** 2)); nl = np.exp(lnn(rl)); W0 = nl ** 2 * tz_w(el) * x[..., None]; ri = np.log(p.rc.values); ji, ui = nod(ri); ni = A.NG_NE * np.exp(lnn(ri)); pw = -0.75 if mode == 'spec' else 0.5; out = np.empty((len(Mdm), nb))
    for b in range(nb):
        j, u = nod(rl[b].ravel()); nn = A.NG_NE * nl[b].ravel(); w0 = W0[b].ravel(); lo = j.min(); j = j - lo
        for a in range(0, len(Mdm), 1000):
            t = Pg[a:a + 1000]; tt = t[:, lo:]; T = (tt[:, j] * (1 - u) + tt[:, j + 1] * u) / nn; w = w0 * T ** pw; out[a:a + 1000, b] = (w * T).sum(1) / w.sum(1) / ((t[:, ji[b]] * (1 - ui[b]) + t[:, ji[b] + 1] * ui[b]) / ni[b])
    return out
def mock_T(name, d, M, y, shape, model, f, mode):
    """physical mock temperatures for one truth halo: pressure integrated from 5 Mpc (no T_out parameter), T at the bins (mode=None) or projected in the annuli"""
    p, lnn, n, mg, ms = geom(name, A.MAP[name], d); z = mf.load_cluster(name).z; mod = P.MODELS[model]; r200 = (3 * 10 ** M / (4 * np.pi * 200 * P.rho_crit(z))) ** (1 / 3); c = 10 ** y if mf.YKIND[model] == 'c' else r200 / (10 ** y * mod.k(shape))
    m = mod.mass3d(RG, P.from_M200_c(mod, M, c, shape, z)); ng = A.NG_NE * n; it = ng * (m + mg + ms) / (A.H.K_HSE * RG); cu = np.concatenate([[0], np.cumsum(0.5 * (it[1:] + it[:-1]) * np.diff(LR))]); Pg = ng[-1] * 0.5 * np.average(p.Tx.values[-3:]) + f * (cu[-1] - cu)
    ri = np.log(p.rc.values); T3 = np.interp(ri, LR, Pg) / (A.NG_NE * np.exp(lnn(ri))); return p, T3 * (rho_cells(m[None], p, lnn, n, mg + ms, mode, f)[0] if mode else 1.0)
def cube(name, model, mode, d):
    fn = A.CAC / f'{mf.F(name)}__{model}__rho_{mode}.npz'
    if fn.exists(): return
    p, lnn, n, mg, ms = geom(name, A.MAP[name], d); z = mf.load_cluster(name).z; mod = P.MODELS[model]; yk = mf.YKIND[model]; gy = mf.GY[yk]; gs = mf.GS.get(model, [None]); M = np.full((len(mf.GM), len(gy), len(gs), len(RG)), np.nan)
    for i, lM in enumerate(mf.GM):
        r200 = (3 * 10 ** lM / (4 * np.pi * 200 * P.rho_crit(z))) ** (1 / 3)
        for j, y in enumerate(gy):
            for k, s in enumerate(gs):
                try: m = mod.mass3d(RG, P.from_M200_c(mod, lM, 10 ** y if yk == 'c' else r200 / (10 ** y * mod.k(s)), s, z))
                except Exception: continue
                if np.all(np.isfinite(m)) and np.all(m > 0): M[i, j, k] = m
    sh = M.shape[:3]; M = M.reshape(-1, len(RG)); ok = np.isfinite(M[:, 0]); r = np.ones((len(M), len(p))); r[ok] = rho_cells(M[ok], p, lnn, n, mg + ms, mode); assert np.isfinite(r).all()
    np.savez_compressed(fn, rho=r.reshape(sh + (len(p),)).astype(np.float32), clipped=float(((r < 0.5) | (r > 1.3)).mean()))
CLIP = (0.05, 20.0)   # guard only; the 0.5-1.3 cap of projT.py removes real factors where ACCEPT n_e is jagged (Abell 963, Abell 1201) and biased gamma in mocks
VOL = True          # proper marginal likelihood over T_out; False: determinant held at rho = 1 (same result in noise-free tests)
def quad_cell(p, D, G, rho, sel, sigmod=0.08, sout=0.5):
    """Q0, Q1, Q2 per cell and constant; T_out ~ N(Tg/rho_N, (sout Tg/rho_N)^2) marginalised per cell (Sherman-Morrison); determinant fixed, see ld"""
    sel = A.thin(D, sel)
    T, Te, v = D['T'][sel], D['Te'][sel], D['v'][sel]; n = len(T); Cn = np.diag(Te ** 2) + sigmod ** 2 * np.outer(T, T) * (0.5 + 0.5 * np.eye(n)); Ci = np.linalg.inv(Cn); sh = G.shape[:3]
    g = np.where(np.isfinite(G[..., sel]), G[..., sel], 1e3).reshape(-1, n); rh = np.clip(rho, *CLIP); tg = D['Tg'] / rh[..., -1].reshape(-1, 1); rh = rh[..., sel].reshape(-1, n); g = g * rh; a = T - rh * v * tg; u = rh * v * sout * tg
    Cu = u @ Ci; uu = 1 + (Cu * u).sum(1); Ca = a @ Ci; au = (Cu * a).sum(1); gu = (Cu * g).sum(1)
    u0 = v * sout * D['Tg']; ld = np.log(1 + u0 @ Ci @ u0)
    if VOL: ld = np.log(uu)
    return ((Ca * a).sum(1) - au ** 2 / uu + ld).reshape(sh), ((Ca * g).sum(1) - au * gu / uu).reshape(sh), (((g @ Ci) * g).sum(1) - gu ** 2 / uu).reshape(sh), -0.5 * np.linalg.slogdet(Cn)[1] - 0.5 * n * np.log(2 * np.pi)
def arrays(mode):
    def f(Dt, inv, model, o):
        d = A.load(); N = Dt.N; q = {}
        for i, n in enumerate(Dt.names):
            if n not in A.MAP or n in o.get('drop', ()): continue
            p = A.prof(d, A.MAP[n], 0.05, 1.0); D = A.build(p); G = np.load(A.CAC / f'{mf.F(n)}__{model}__res.npz')['G'].astype(float); rho = np.load(A.CAC / f'{mf.F(n)}__{model}__rho_{mode}.npz')['rho'].astype(float); q[i] = quad_cell(p, D, G, rho, D['r'] >= o.get('rmin', 0.05) - 1e-9); shp = G.shape[:3]
        Q = np.zeros((3, N) + shp); c0 = np.zeros(N); on = np.zeros(N, bool)
        for i, (a, b, c, e) in q.items(): Q[0, i], Q[1, i], Q[2, i] = a, b, c; c0[i] = e; on[i] = True
        return dict(Q=Q, c0=c0, on=on)
    return f
if __name__ == '__main__':
    t0 = time.time(); c = sys.argv[1]
    if c == 'cubes':
        d = A.load(); inv = A.H.inventory().set_index('cluster'); L = [n for n in inv.index[inv.sl] if n in A.MAP]
        for n in L[int(sys.argv[3])::int(sys.argv[4])]:
            for m in lib.MODELS: cube(n, m, sys.argv[2], d)
            print(n, f'{time.time()-t0:.0f}s', flush=True)
    elif c == 'check':
        sys.path.insert(0, str(A.ROOT / 'scripts/analysis/robustness')); import projT as PJ; d = A.load()
        for n in ('Abell 383', 'Abell2744', 'MACSJ 1206'):
            p, lnn, ne, mg, ms = geom(n, A.MAP[n], d); z = mf.load_cluster(n).z; lM = json.load(open(A.ROOT / f'outputs/dm_isolation/components_{mf.F(n)}_v2.json'))['logM200_dm_ref']; M = P.NFW.mass3d(RG, P.from_M200_c(P.NFW, lM, 10 ** 0.67, None, z))[None]
            for mode in ('spec', 'ew'):
                r0 = PJ.rho_factors(n, A.MAP[n], mode, d=d)[1]; r1 = rho_cells(M, p, lnn, ne, mg, mode)[0]; print(n, mode, 'max |difference| rho', abs(r1 - r0).max().round(4), 'range', r0.min().round(2), r0.max().round(2), '| with BCG', abs(rho_cells(M, p, lnn, ne, mg + ms, mode)[0] - r0).max().round(3))
            D = A.build(p); G = np.load(A.CAC / f'{mf.F(n)}__gnfw__res.npz')['G'].astype(float); sel = D['r'] > 0; q = p.copy(); q['Tx'] = p.Tx / r0; q['Txe'] = p.Txe / r0; o = R.quad(A.build(q), G, sel); w = quad_cell(p, D, G, np.broadcast_to(r0, G.shape), sel)
            l0 = -0.5 * (o[0] - 1.7 * o[1] + 0.7225 * o[2]); l1 = -0.5 * (w[0] - 1.7 * w[1] + 0.7225 * w[2]); k = l0 > l0.max() - 10; e = (l1 - l1.max()) - (l0 - l0.max()); print(n, 'lnL max diff within 10 of peak', abs(e[k]).max().round(3), 'cells', k.sum())
    else:
        mode, m = sys.argv[2:4]; Dt = MF.Data([m]); inv = A.H.inventory().set_index('cluster'); L = Dt.C(m, int(A.SALP)); hs = arrays(mode)(Dt, inv, m, {}); h = R.HierR(m, Dt.z, L, hs); X = [R.job(m, Dt.z, L, hs, {}, s, 4000, 1300) for s in (0, 1)]
        ch = [x[2].astype(float) for x in X]; cv = mf.convergence(ch, h.names, [x[3] for x in X]); fl = np.concatenate([x.reshape(-1, x.shape[-1]) for x in ch]); el, pk, _ = mf.loo_pointwise(h, fl); q = lambda x: [float(np.percentile(fl[:, h.names.index(x)], v)) for v in (16, 50, 84)]
        o = dict(mode=mode, model=m, elpd_i=[float(x) for x in el], k_i=[float(x) for x in pk], rhat=float(cv.rhat.max()), b0=q('b0'), sigb=q('sigb'), **F.popstats(m, h.names, fl, float(np.median(Dt.z)))); json.dump(o, open(A.OUTD / f'rfit_projcell_{mode}_{m}.json', 'w'), indent=1); print(mode, m, 'elpd', round(el.sum(), 1), 'kmax', round(pk.max(), 2), 'rhat', round(o['rhat'], 3), o.get('gamma'), o['rm2'], f'{time.time()-t0:.0f}s')
