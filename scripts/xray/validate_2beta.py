"""Validate 2-beta vs single-beta: Mgas(<1 Mpc) ratio (same core_excised) for clusters with good single-beta fits. Writes outputs/xray/gas_fits_2beta_validation.csv"""
import sys; from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import config, sb_2beta as S2
a = pd.read_csv(config.XRAY_OUT / 'gas_fits.csv'); b = pd.read_csv(config.XRAY_OUT / 'gas_fits_2beta.csv')
rows = []
for _, r in b.iterrows():
    s = a[(a.name == r['name']) & (a.core_excised == r.core_excised)]
    if not len(s): continue
    s = s.iloc[0]
    m1 = float(S2.mgas_mpc(s.n_e0, s.rc_kpc, 0.0, 1.0, s.beta)[0])
    rows.append(dict(name=r['name'], core_excised=r.core_excised, mgas1_single=m1, mgas1_2beta=r.mgas_1Mpc_Msun, ratio=r.mgas_1Mpc_Msun / m1,
                     cash_single=s.cash_per_dof, cash_2beta=r.cash_per_dof, beta_single=s.beta, beta_2beta=r.beta))
d = pd.DataFrame(rows); d.to_csv(config.XRAY_OUT / 'gas_fits_2beta_validation.csv', index=False)
print(d.round(3).to_string(index=False))
b['usable_2beta'] = b.cash_per_dof < 2.5      # rescue criterion: Cash/dof<2.5 (single-beta failures had 3.5-76); beta>1.5 stays flagged
b.to_csv(config.XRAY_OUT / 'gas_fits_2beta.csv', index=False)
print(b[b.core_excised == 0][['name', 'cash_per_dof', 'usable_2beta']].round(2).to_string(index=False))
