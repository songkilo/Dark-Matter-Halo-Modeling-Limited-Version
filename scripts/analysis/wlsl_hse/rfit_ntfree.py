"""Real-data joint gNFW fit with a FREE radial hydrostatic-bias amplitude A: thermal fraction w(r) = 1 - A f_nt(r) (Nelson+14 shape). python rfit_ntfree.py <n1|flat|fix0|fix1> <seed> [nsteps]
A prior: n1 = N(1, 0.5) on [0, 3]; flat = U(0, 3); fix0 / fix1 = A held at 0 / 1 (code check). b0 ~ N(0, 0.2) in all, so A can take over the bias. ln L per cluster interpolated linearly between nodes of A (step 0.5)."""
import sys, json, numpy as np, acc_lib as A, mf, multi_fit as MF, res_fit as R, hse_fit as F
NODES = np.arange(0, 3.01, 0.5)
class HierA(R.HierR):
    def __init__(self, z, L, hss, mode):
        super().__init__('gnfw', z, L, hss[0], 0.0, 0.2); self.mode = mode; self.names += ['A']; self.lo = np.append(self.lo, 0.0); self.hi = np.append(self.hi, 3.0); self.k += 1
        self.nq = [(self.prep(h['Q']), dict(c0=h['c0'], on=h['on'], Q=None)) for h in hss]
    def at(self, k, th): (self._q, self._u, self.cells), self.hs = self.nq[k]; return super().per_cluster(th)
    def per_cluster(self, th):
        x = {'fix0': 0.0, 'fix1': 1.0}.get(self.mode, th[-1]) / 0.5; k = min(int(x), len(NODES) - 2); t = x - k
        return self.at(k, th) if t < 1e-9 else (1 - t) * self.at(k, th) + t * self.at(k + 1, th)
    def lp(self, th):
        v = super().lp(th); return v - 0.5 * ((th[-1] - 1) / 0.5) ** 2 if self.mode == 'n1' else v
def load():
    Dt = MF.Data(['gnfw']); inv = A.H.inventory().set_index('cluster'); f0 = A.fnt14; hss = []
    for a in NODES: A.fnt14 = lambda r, R2, a=a: a * f0(r, R2); hss.append(R.arrays(Dt, inv, 'gnfw', dict(nt14=True)))
    A.fnt14 = f0; return Dt, hss
if __name__ == '__main__':
    mode, sd = sys.argv[1], int(sys.argv[2]); ns = int(sys.argv[3]) if len(sys.argv) > 3 else 4000; Dt, hss = load(); h = HierA(Dt.z, Dt.C('gnfw', int(A.SALP)), hss, mode)
    ch, lp, tau = mf.run_emcee(h, 7300 + sd, nw=40, nsteps=ns, burn=ns // 3); flat = ch.reshape(-1, ch.shape[-1]).astype(float); ps = F.popstats('gnfw', h.names, flat, float(np.median(Dt.z)))
    q = lambda n: [float(np.percentile(flat[:, h.names.index(n)], p)) for p in (2.5, 16, 50, 84, 97.5)]
    o = dict(mode=mode, seed=sd, nsteps=ns, gamma=ps['gamma'], rm2=ps['rm2'], b0=q('b0'), A=q('A'), corr_gA=float(np.corrcoef(mf.shape_mean(h.names, flat, 'gnfw'), flat[:, -1])[0, 1]), lpmax=float(lp.max()), tau=float(np.nanmax(tau)))
    json.dump(o, open(A.OUTD / f'rfit_ntfree_{mode}_{sd}.json', 'w'), indent=1); print({k: (np.round(v, 3).tolist() if not isinstance(v, str) else v) for k, v in o.items()}, flush=True)
