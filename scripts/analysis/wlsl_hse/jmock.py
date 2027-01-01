"""PROPER joint mocks: WL g_t + multi-radius SL M2D + resolved ACCEPT T(r) all regenerated from the SAME truth halo per cluster (no real likelihood grid held fixed).
python jmock.py <truth nfw|g135> <rmin> <rep0> <rep1> [nsteps]   truth halos from WL(+prior) pool (SL-unconstrained, FREE), SL multi data regenerated, T(r) a ~ N(f G[M,y] , C), ln f ~ N(ln .85,.15).
Env JM_TRI=1: triaxial truths (random orientation, tri.axis_ratios); T(r) from the spherically averaged 3D mass of the same halo. Env JM_SEL: rnd (theta_E>0) | imp (theta_E matched to the observed one within its error) | ge (theta_E >= observed). Both unset = original spherical, SL-unconstrained design.
Env JM_NT=k: hydrostatic bias growing with radius, thermal fraction w(r) = 1 - k f_nt(r) (Nelson+14, acc_lib.fnt14; k=1 published, 2 and 3 stress tests); f is divided by w(0.3 Mpc), so the bias at 0.3 Mpc stays 15% and only the radial shape changes. The fits do not know about w(r).
Env JM_PROJ=spec|ew|none: physical T(r) (pressure integrated from 5 Mpc), projected along the line of sight (none: 3D T at the bins); two joint fits: 'joint' = paper baseline (T taken as 3D), 'jproj' = projection computed per grid cell (projcell.py, spec weights).
Fits: joint gNFW (HierR) and WL+SL-only gNFW (mf.Hier) on the same mock data. -> jmock_<tag>.csv"""
import sys, pathlib, warnings; warnings.filterwarnings('ignore')
HERE = pathlib.Path(__file__).parent; ROOT = HERE.parents[2]
for p in (ROOT / 'scripts/analysis/wlsl_multi', ROOT / 'scripts/analysis/wlsl_triax', ROOT / 'scripts/analysis/wlsl'): sys.path.insert(0, str(p))
import numpy as np, pandas as pd, acc_lib as A, mf, lib, multi_fit as MF, res_fit as R, hse_fit as F
import os, gamma_calib as GC, calib_multi as CM, cm_sel as CS, tri
from tri import axis_ratios, tri_factor, NPH, KPOOL, names, N, Rotation
from lib import T, P
truth, rmin, r0, r1 = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); NS = int(sys.argv[5]) if len(sys.argv) > 5 else 2000
GT = 1.35 if truth == 'g135' else (float(truth[1:]) / 100 if truth != 'nfw' else 1.0); GC.GAM['g14'] = GT   # truth gamma = gNFW grid node exactly (e.g. g120, g150)
tr = 'sph_nfw' if truth == 'nfw' else 'sph_g14'; tm = 'nfw' if truth == 'nfw' else 'gnfw'; TRI, SEL = os.environ.get('JM_TRI') == '1', os.environ.get('JM_SEL', ''); tag = f'{truth}' + (f"_{'tri' if TRI else 'sph'}{SEL}" if TRI or SEL else '') + (f"_nt{os.environ['JM_NT']}" if 'JM_NT' in os.environ else '') + f'_r{rmin:g}_{r0}_{r1}'; PJM = os.environ.get('JM_PROJ', ''); tag = tag.replace('_r0', f'_p{PJM}_r0', 1) if PJM else tag; NT = float(os.environ.get('JM_NT', 0))
CM.Clus3.FREE = True
class CJ(CM.Clus3):
    def pool2(self, truth_, rng, K=KPOOL):
        d = dict(zip(['muM', 'sM', 'a', 'sig', 's0', 'ss'], self.hyp)); GM, gy = mf.GM, mf.GY[mf.YKIND[self.model]]; gs = mf.GS.get(self.model)
        lp = self.L - self.L[np.isfinite(self.L)].max(); lp = lp + (-0.5 * ((GM[:, None, None] - d['muM']) / d['sM']) ** 2 - 0.5 * ((gy[None, :, None] - d['a']) / d['sig']) ** 2)
        if self.truth_sh is not None:
            m = np.full(lp.shape[2], -np.inf); m[np.argmin(abs(gs - self.truth_sh))] = 0; lp = lp + m[None, None]
        lp[~np.isfinite(self.L)] = -np.inf; pr_ = np.exp(lp - lp.max()).ravel(); pr_ /= pr_.sum(); idx = rng.choice(pr_.size, K, p=pr_); iM, iy, _ = np.unravel_index(idx, lp.shape)
        PR, KV, Mv, yv = [], [], [], []; TH, EL = [], []; tf = [(np.ones(NPH), 1.0)] * K
        if TRI: q3, s3 = axis_ratios(rng, K, 0.55); Rs = Rotation.random(K, random_state=int(rng.integers(1 << 31))).as_matrix(); tf = [tri_factor(Rs[k], q3[k], s3[k]) for k in range(K)]
        for k in range(K):
            M = GM[iM[k]] + 0.05 * rng.uniform(-1, 1); y = gy[iy[k]] + 0.5 * (gy[1] - gy[0]) * rng.uniform(-1, 1); Mv.append(M); yv.append(y)
            try:
                if SEL: r = CS.ClusS.pred3(self, M, y, self.truth_sh, *tf[k], T._bias(10 ** M, self.cl.z), rng); TH.append(0.0 if r is None else r[2]); r = None if r is None else (r[0], r[1] if self.multi else r[2])
                else: r = self.pred2(M, y, self.truth_sh, *tf[k], T._bias(10 ** M, self.cl.z), rng)
            except Exception:
                r = None
                if SEL and len(TH) < k + 1: TH.append(0.0)
            EL.append(tf[k][1] ** -0.5)
            if r is None: PR.append(np.zeros(len(self.cl.R))); KV.append(np.full(len(self.Rk), 1e3) if self.multi else 0.0)
            else: PR.append(r[0]); KV.append(r[1])
        PR, KV = np.array(PR), np.array(KV)
        if self.multi: r = KV - self.dd; chi = np.einsum('ki,ij,kj->k', r, self.Ci, r); w = np.where(KV[:, 0] < 900, 1.0, 0.0)            # SL-unconstrained
        else: th0, e, _ = self.cl.thE; sd = np.sqrt(e ** 2 + (lib.SIG_MOD * th0) ** 2); w = (KV > 0).astype(float)   # thetaE-only clusters: SL-unconstrained too, theta_E regenerated per rep (theta_E > 0 required)
        if SEL in ('imp', 'ge'):
            th = np.array(TH); t0, e0, _ = self.cl.thE; ok = (th > 0) & (w > 0); w = (np.exp(-0.5 * ((th - t0) ** 2) / (e0 ** 2 + (lib.SIG_MOD * t0) ** 2)) if SEL == 'imp' else (th >= t0).astype(float)) * ok
            if w.sum() <= 0 or 1 / np.sum((w / w.sum()) ** 2) < 5: w = np.zeros(K); w[np.argsort(np.where(ok, abs(th - t0) if SEL == 'imp' else -th, 1e9))[:max(10, K // 100)]] = 1.0; print('few candidates', self.name, flush=True)   # observed theta_E at the edge of the candidate range: closest / strongest 1%
        w = w / max(w.sum(), 1e-300); return PR, w, dict(EL=np.array(EL), KV=KV, Mv=np.array(Mv), yv=np.array(yv), ess=1 / np.sum(w ** 2))
def interp(G, M, y, s):
    fm = (M - mf.GM[0]) / (mf.GM[1] - mf.GM[0]); fy = (y - mf.GY['c'][0]) / (mf.GY['c'][1] - mf.GY['c'][0]); i0 = int(np.clip(np.floor(fm), 0, G.shape[0] - 2)); j0 = int(np.clip(np.floor(fy), 0, G.shape[1] - 2))
    u = np.clip(fm - i0, 0, 1); v = np.clip(fy - j0, 0, 1); c = G[i0:i0 + 2, j0:j0 + 2, s]
    if not np.isfinite(c).all(): return G[int(round(fm)), int(round(fy)), s]
    return (1 - u) * (1 - v) * c[0, 0] + u * (1 - v) * c[1, 0] + (1 - u) * v * c[0, 1] + u * v * c[1, 1]
Dt = MF.Data(['gnfw']); Dm, z = Dt.Dm, Dt.z; assert list(Dt.names) == list(names); SL = [Dt.sl('gnfw', i, 0) for i in range(N)]; dat = A.load(); ish = int(np.argmin(abs(mf.GS['gnfw'] - GT)))
rng0 = np.random.default_rng(sum(map(ord, truth)) + 5); pools = []; Xd = {}; Gt = {}; Gf = {}
for i in range(N):
    C = CJ(i, tr, 0.0); PRp, w, inf = C.pool2(tr, np.random.default_rng(rng0.integers(1 << 31))); pools.append((PRp, w, C.D['C'], inf, C))
    n = names[i]
    if n in A.MAP: Xd[i] = A.build(A.prof(dat, A.MAP[n], 0.05, 1.0)); Gt[i] = np.load(A.CAC / f'{mf.F(n)}__{tm}__res.npz')['G'].astype(float); Gf[i] = np.load(A.CAC / f'{mf.F(n)}__gnfw__res.npz')['G'].astype(float)
R2 = {i: A.r200m(names[i], float(z[i])) for i in Xd} if NT else {}
print(tag, 'pools done; X-ray clusters', len(Xd), 'ess min/med', round(min(p[3]['ess'] for p in pools), 1), round(float(np.median([p[3]['ess'] for p in pools])), 1), flush=True)
import projcell as PC
Rho = {i: np.load(A.CAC / f'{mf.F(names[i])}__gnfw__rho_spec.npz')['rho'].astype(float) for i in Xd} if PJM else {}
import resume; rows = resume.rows(A.OUTD / f'jmock_{tag}.csv')
for rep in resume.todo(rows, r0, r1):
    rng = np.random.default_rng(900 + rep + 31 * sum(map(ord, truth))); el = []; g = []; SLr = list(SL); Q = np.zeros((3, N) + Gf[next(iter(Gf))].shape[:3]); c0 = np.zeros(N); on = np.zeros(N, bool); Qp = Q.copy(); cp = c0.copy()
    for i in range(N):
        PRp, w, Cc, inf, C = pools[i]; j = rng.choice(len(w), p=w); el.append(inf['EL'][j]); g.append(PRp[j] * (1 + 0.055 * rng.standard_normal()) + rng.multivariate_normal(np.zeros(PRp.shape[1]), Cc))
        if C.multi: ok, dd0, Cm = MF.datacov(MF.BYNAME[names[i]]); dv = inf['KV'][j] + rng.multivariate_normal(np.zeros(len(dd0)), Cm); SLr[i] = Dt.sl('gnfw', i, 0, dvec=dv)
        else:
            o = Dm['gnfw'][i]['thE']; th0, e0 = o[:2]; o2 = np.array(o, float); o2[0] = max(inf['KV'][j] + np.sqrt(e0 ** 2 + (lib.SIG_MOD * th0) ** 2) * rng.standard_normal(), 0.5)
            Dm['gnfw'][i]['thE'] = o2; SLr[i] = Dt.sl('gnfw', i, 0); Dm['gnfw'][i]['thE'] = o
        if i in Xd:
            Gtr = interp(Gt[i], inf['Mv'][j], inf['yv'][j], 0 if tm == 'nfw' else ish); f = np.exp(rng.normal(np.log(0.85), 0.15)); d = dict(Xd[i]); mean = f * Gtr
            if NT: wr = 1 - NT * A.fnt14(d['r'], R2[i]); w3 = 1 - NT * A.fnt14(0.3, R2[i]); mean = f * Gtr * wr / w3 + d['Tg'] * d['v'] * (wr / wr[-1] - 1)
            d['a'] = rng.multivariate_normal(mean, d['C']); sel = d['r'] >= rmin - 1e-9
            if PJM:
                px, Tm = PC.mock_T(names[i], dat, inf['Mv'][j], inf['yv'][j], None if tm == 'nfw' else GT, tm, f, None if PJM == 'none' else PJM); Cn = np.diag(px.Txe.values ** 2) + 0.08 ** 2 * np.outer(Tm, Tm) * (0.5 + 0.5 * np.eye(len(Tm)))
                px = px.copy(); px['Tx'] = np.maximum(rng.multivariate_normal(Tm, Cn), 0.5); d = A.build(px); Qp[0, i], Qp[1, i], Qp[2, i], cp[i] = PC.quad_cell(px, d, Gf[i], Rho[i], sel)
            Q[0, i], Q[1, i], Q[2, i], c0[i] = R.quad(d, Gf[i], sel); on[i] = True
    L = np.array([lib.wl_loglike(Dm['gnfw'][i], g[i]) + SLr[i] for i in range(N)]); hs = dict(Q=Q, c0=c0, on=on); out = dict(truth=truth, rep=rep, elong=float(np.mean(el)))
    for k, h in (('wlsl', mf.Hier('gnfw', z, L, False)), ('joint', R.HierR('gnfw', z, L, hs))) + ((('jproj', R.HierR('gnfw', z, L, dict(Q=Qp, c0=cp, on=on))),) if PJM else ()):
        ch, lp, tau = mf.run_emcee(h, 800 + rep, nw=24, nsteps=NS, burn=NS // 3); flat = ch.reshape(-1, ch.shape[-1]).astype(float); ps = F.popstats('gnfw', h.names, flat, float(np.median(z)))
        out.update({f'{k}_g16': ps['gamma'][0], f'{k}_g': ps['gamma'][1], f'{k}_g84': ps['gamma'][2], f'{k}_rm2': ps['rm2'][1], f'{k}_tau': float(np.max(tau)), **{f'{k}_s{r}_{q}': ps[f'slope{r}'][j] for r in (50, 100) for j, q in enumerate((16, 50, 84))}})
        if k == 'joint': out['b0'] = float(np.median(flat[:, h.names.index('b0')]))
    rows.append(out); print(tag, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in out.items()}, flush=True); pd.DataFrame(rows).to_csv(A.OUTD / f'jmock_{tag}.csv', index=False)
