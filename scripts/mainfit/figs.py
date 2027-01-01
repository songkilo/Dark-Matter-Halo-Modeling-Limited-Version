"""Per-cluster DM profile figures + population trend figure. python scripts/mainfit/figs.py"""
import sys, warnings; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import numpy as np, pandas as pd, mf, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')
t = pd.read_csv(mf.OUT / 'sample.csv'); S = {m: np.load(mf.OUT / f'samples_{m}.npz', allow_pickle=True) for m in mf.MODELS}
COL = dict(nfw='C0', gnfw='C1', einasto='C2', beta='C3', burkert='C4'); ND = 30; rr = np.logspace(-1.7, 0.45, 80)
def params(m, i, d):
    M, y, s = S[m]['samples'][i, d]; mod = mf.P.MODELS[m]; z = S[m]['z'][i]
    sh = None if m in ('nfw', 'burkert') else float(s)
    if m == 'beta':
        r200 = (3 * 10 ** M / (4 * np.pi * 200 * mf.P.rho_crit(z))) ** (1 / 3); c = r200 / (10 ** y * mod.k(sh))
    else: c = 10 ** y
    return M, c, sh
for page in (0, 1):
    for kind in ('gt', 'rho'):
        fig, axs = plt.subplots(5, 6, figsize=(24, 16)); axs = axs.ravel()
        for p, i in enumerate(range(page * 26, min(52, page * 26 + 26))):
            ax = axs[p]; cl = mf.load_cluster(t.cluster[i])
            if kind == 'gt': ax.errorbar(cl.R, cl.g, np.sqrt(np.diag(cl.C)), fmt='ko', ms=3, lw=1)
            for m in mf.MODELS:
                ys = []
                for d in range(ND):
                    M, c, sh = params(m, i, d)
                    if kind == 'gt': ys.append(mf.T.predict(cl, dict(logM200=M, c=c, shape=sh, f_mis=mf.FMIS, sig_off=mf.SIGOFF), m))
                    else:
                        pp = mf.P.from_M200_c(mf.P.MODELS[m], M, c, sh, cl.z); ys.append(rr ** 2 * mf.P.MODELS[m].rho(rr, pp))
                ys = np.array(ys); x = cl.R if kind == 'gt' else rr
                ax.plot(x, np.median(ys, 0), COL[m], lw=1.3, label=m)
                if m == 'nfw': ax.fill_between(x, *np.percentile(ys, [16, 84], axis=0), color=COL[m], alpha=0.2)
            ax.set_xscale('log' if kind == 'rho' else 'linear'); 
            if kind == 'rho': ax.set_yscale('log')
            ax.set_title(f'{cl.name} z={cl.z:.2f} S/N={t.snr_quad[i]:.1f}', fontsize=9)
            if p == 0: ax.legend(fontsize=7)
            ax.set_xlabel('R [Mpc]' if kind == 'gt' else 'r [Mpc]', fontsize=7); ax.set_ylabel('g_t' if kind == 'gt' else 'r^2 rho_DM [Msun/Mpc]', fontsize=7)
        for ax in axs[p + 1:]: ax.axis('off')
        fig.suptitle(('Reduced tangential shear: data (v2) vs total model (DM+gas+stars), median of 30 posterior draws, NFW 68% band' if kind == 'gt' else 'DM density profile r^2 rho(r), median of 30 posterior draws, NFW 68% band') + f' (page {page + 1}/2)')
        fig.tight_layout(); fig.savefig(mf.OUT / f'{"gt_fits" if kind == "gt" else "rho_profiles"}_{page + 1}.png', dpi=60); plt.close(fig)
# population trend: y vs z
fig, axs = plt.subplots(1, 5, figsize=(22, 4))
for ax, m in zip(axs, mf.MODELS):
    s = S[m]['samples'][:, :, 1]; z = S[m]['z']; h = np.load(mf.OUT / f'hyper_main_{m}_1.npz', allow_pickle=True); nm = list(h['names']); f = h['flat']; xm = float(h['xm'])
    ax.errorbar(z, np.median(s, 1), [np.median(s, 1) - np.percentile(s, 16, 1), np.percentile(s, 84, 1) - np.median(s, 1)], fmt='o', ms=3, alpha=.6)
    zz = np.linspace(0.03, 0.9, 40); xx = np.log10(1 + zz) - xm; ii = np.random.default_rng(0).choice(len(f), 300)
    mu = np.array([f[k][nm.index('a')] + f[k][nm.index('B')] * xx + f[k][nm.index('C')] * (np.median(S[m]['samples'][:, :, 0]) - mf.MPIV) for k in ii])
    ax.fill_between(zz, *np.percentile(mu, [16, 84], 0), color='C1', alpha=.4); ax.plot(zz, np.median(mu, 0), 'C1'); ax.set_title(m); ax.set_xlabel('z')
    ax.set_ylabel('log10 r_c [Mpc]' if m == 'beta' else 'log10 c_-2')
fig.tight_layout(); fig.savefig(mf.OUT / 'trend_vs_z.png', dpi=80)
print('figs ok')
