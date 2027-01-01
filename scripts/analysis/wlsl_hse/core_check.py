"""Check of the core mocks: likelihood against r_core for mocks with known truth, summed over clusters, (a) M and c of every cluster free (profile), (b) M and c at the truth."""
import sys, numpy as np, acc_lib as A, core_lib as CL, multi_fit as MF, res_fit as R, gmock
from scipy.special import logsumexp
inv = A.H.inventory().set_index('cluster'); Dt = MF.Data(['cnfw']); hs0 = R.arrays(Dt, inv, 'cnfw', {}); f = np.exp(np.log(.85) + .15 * R.GH)
for ks in (8, 9, 11):
    G = gmock.Gen(Dt, 'cnfw', ks, hs0); pr, fx, chi = [], [], []
    for rep in range(12):
        dr = G.draw(np.random.default_rng([5, ks, rep])); L, h = gmock.like(Dt, 'cnfw', dr); a = b = 0
        for i in range(Dt.N):
            l = np.where(np.isfinite(L[i]), L[i], -1e9)
            if h['on'][i]: q = h['Q'][:, i]; l = l + logsumexp(-0.5 * (q[0][..., None] - 2 * f * q[1][..., None] + f ** 2 * q[2][..., None]) + R.LGW, axis=-1)
            a = a + l.reshape(-1, l.shape[-1]).max(0); c = dr[i][3]; b = b + l[c[0], c[1]]
        pr.append(a - a[ks]); fx.append(b - b[ks])
    print('truth %.0f kpc' % 10 ** (CL.GS_C[ks] + CL.S0)); 
    for n, v in (('profile', pr), ('M,c known', fx)): v = np.array(v); print('  ', n, 'mean dlnL vs r_core:', {int(10 ** (CL.GS_C[k] + CL.S0)): round(float(v[:, k].mean()), 1) for k in (0, 4, 6, 8, 9, 10, 11, 12, 13)}, 'best node', np.round(10 ** (CL.GS_C[v.argmax(1)] + CL.S0)).astype(int).tolist())
