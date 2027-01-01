"""52-cluster model weights from loo_pointwise.npz (main fits, trend=1) -> loo_weights.csv: stacking and pseudo-BMA. python scripts/mainfit/loo_weights.py [folder]"""
import sys; sys.path.insert(0, str(__import__('pathlib').Path(__file__).parent))
import numpy as np, pandas as pd, mf
from pathlib import Path


stacking = mf.stacking


def pbma(E): s = E.sum(0); w = np.exp(s - s.max()); return w / w.sum()


if __name__ == '__main__':
    D = Path(sys.argv[1]) if len(sys.argv) > 1 else mf.OUT; z = np.load(D / 'loo_pointwise.npz'); E = np.column_stack([z[f'main|{m}|1'][0] for m in mf.MODELS])
    t = pd.DataFrame(dict(model=mf.MODELS, weight=stacking(E), weight_pbma=pbma(E))); print(t.round(3).to_string())
    if D == mf.OUT: t.to_csv(D / 'loo_weights.csv', index=False)
