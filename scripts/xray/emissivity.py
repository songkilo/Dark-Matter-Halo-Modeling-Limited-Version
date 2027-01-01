"""Photon-flux-per-APEC-norm for the S0 -> n_e0 conversion (needs Sherpa/XSPEC, i.e. run in the CIAO env).

Why no ARF/RMF is needed: the pipeline's exposure map is in cm^2 s count/photon (fluximage units=default), so
counts / exposure = observed photon flux (photon/cm^2/s) at the 1.5 keV effective energy. What the conversion needs
is therefore the absorbed *photon* flux of an APEC model in 0.5-2 keV observed band for unit normalisation:
    F1(kT, z, nH, Z) = int_{0.5}^{2} dE  [phabs * apec](E; norm=1)      [photon cm^-2 s^-1]
XSPEC norm = 1e-14/(4 pi [D_A (1+z)]^2) * int n_e n_H dV. The residual error from using a monochromatic 1.5 keV
exposure map vs. the true spectral weighting is a few percent for kT>2 keV (documented limitation).
Assumptions: abundance table 'angr' (set below; change to 'wilm' if you compare with a paper that used it), Z=0.3 Zsun,
cross sections 'vern', n_e/n_H = 1.2 enters only in sb_profile_fit.s0_to_ne0, not here.

Usage (CIAO env):  python emissivity.py --T 5 --z 0.3 --nh 0.02     -> prints F1
                   python emissivity.py --grid cluster_list        -> writes outputs/xray/emissivity_grid.csv
Output grid is consumed by sb_profile_fit.emissivity_lookup() (log-interpolated in kT at fixed z, nH).
"""
import argparse, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent))
import config

KT_GRID = np.array([1, 1.5, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20.0])
BAND = (0.5, 2.0)


def photon_flux_per_norm(kT, z, nh22, Z=0.3, band=BAND, nbin=120):
    from sherpa.astro import xspec            # ImportError outside the CIAO env
    xspec.set_xsabund('angr'); xspec.set_xsxsect('vern')
    ab, ap = xspec.XSphabs('ph_tmp'), xspec.XSapec('ap_tmp')
    ab.nH = nh22; ap.kT = float(kT); ap.Abundanc = Z; ap.redshift = z; ap.norm = 1.0
    m = ab * ap
    e = np.linspace(band[0], band[1], nbin + 1)
    return float(np.sum(m(e[:-1], e[1:])))


def build_grid(rows, out):
    """rows: iterable of (cluster, z, nh22). Writes long-format csv cluster,z,nh22,kT,F1."""
    import csv
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['cluster', 'z', 'nh22', 'kT', 'F1_ph_cm2_s_per_norm'])
        for cl, z, nh in rows:
            for T in KT_GRID:
                w.writerow([cl, z, nh, T, photon_flux_per_norm(T, z, nh)])
    print('wrote', out)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--T', type=float); ap.add_argument('--z', type=float); ap.add_argument('--nh', type=float, default=0.03)
    ap.add_argument('--grid', help="'cluster_list' = every cluster in gas_beta_params.csv (z) with nH from data/xray/cluster_T_nH.csv (default 0.03)")
    a = ap.parse_args()
    if a.T:
        print('F1 =', photon_flux_per_norm(a.T, a.z, a.nh), 'photon/cm2/s per unit norm (0.5-2 keV observed, phabs*apec)')
    elif a.grid:
        import pandas as pd
        g = pd.read_csv(config.DATA_DIR / 'gas_beta_params.csv')
        nhf = config.DATA_DIR / 'xray' / 'cluster_T_nH.csv'
        nh = pd.read_csv(nhf).set_index('cluster')['nH_1e22'].to_dict() if nhf.exists() else {}
        rows = [(r['name'], r['z'], float(nh.get(r['name'], np.nan)) if np.isfinite(nh.get(r['name'], np.nan)) else 0.03) for _, r in g.iterrows()]
        build_grid(rows, config.XRAY_OUT / 'emissivity_grid.csv')
