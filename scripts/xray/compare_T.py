"""Our spectral T (outputs/xray/T_fits.csv) vs published T (data/xray/cluster_T_nH.csv). Prints table + median ratio."""
import re, sys
import pandas as pd
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2]))
import config
D, O = config.DATA_DIR, config.OUT_DIR
k = lambda s: re.sub(r'[^a-z0-9]', '', str(s).lower())
a = pd.read_csv(O/'xray/T_fits.csv'); b = pd.read_csv(D/'xray/cluster_T_nH.csv')
a['k'] = a.cluster.map(k); b['k'] = b.cluster.map(k)
m = a.merge(b[['k', 'T_keV', 'T_source']], on='k')
m['ratio'] = m['T']/m['T_keV']
m['rel_err'] = (m.T_hi - m.T_lo)/2/m['T']
m['flag'] = ((m.ratio < 0.75) | (m.ratio > 1.33) | (m['T'] >= 19.9)).map({True: 'OUT', False: ''})
print(m[['cluster_x' if 'cluster_x' in m else 'cluster', 'T', 'T_lo', 'T_hi', 'T_keV', 'ratio', 'cstat_dof', 'n_obsid', 'flag']].round(2).to_string(index=False))
ok = m[m['T'] < 19.9]
print(f"\nN={len(m)} (T<19.9: {len(ok)}); median ratio all {m.ratio.median():.3f}, T<19.9 {ok.ratio.median():.3f}; scatter(std log10) {ok.ratio.map(lambda x: __import__('math').log10(x)).std():.3f}")
m.drop(columns='k').to_csv(O/'xray/T_vs_published.csv', index=False)
