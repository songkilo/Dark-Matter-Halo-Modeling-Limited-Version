"""Sim-realism experiments for the A1689/HSC gap.  Each variant modifies the tuned sim config (data/shapes/calib_A1689_HSC_r0c1.json),
runs `--nf` fields (8 renderings each), applies the BASELINE m(S/N,size) table and reports the residual multiplicative bias per
S/N bin: (1+m_variant)/(1+m_table) is the ratio ours/truth we would get on real data if the real data looked like the variant.
   python scripts/shapes/hsc_sim_exp.py <variant> [--nf 8] [--jobs 4]      -> outputs/shapes/hsc_sim_exp.json (appended)
Variants: base, acf (measured data noise ACF), n1 (all exponential), n4mix (bulge heavy), clump (30% flux in knots), small (sizes x0.85)."""
import argparse, json, sys, time
from dataclasses import asdict
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
import config
from shapes import sims, pipeline as pl, calib

NAME = 'A1689_HSC_r0c1'
BINS = [10, 14, 19, 27, 37, 70, 1e5]
OUT = config.SHAPES_OUT / 'hsc_sim_exp.json'
VARIANTS = dict(
    base={},
    acf=dict(noise_acf=str(config.SHAPES_WORK / NAME / 'acf_data.npy')),
    n1=dict(nser_choices=(1.0,), nser_p=(1.0,)),
    n4mix=dict(nser_choices=(1.0, 2.5, 4.0), nser_p=(.3, .3, .4)),
    disk=dict(nser_choices=(0.8, 1.0, 1.5), nser_p=(.3, .5, .2)),
    clump=dict(clump_frac=0.3),
    small=dict(r_scale=0.85),
    big=dict(r_scale=1.15),
)


def run(variant, nf=8, jobs=4, seed0=5001, g0=0.05, extra=None):
    C = json.load(open(ROOT / 'data' / 'shapes' / f'calib_{NAME}.json'))
    cfg_d = {**C['config'], **VARIANTS.get(variant, {}), **(extra or {})}
    cfg = sims.SimConfig(**cfg_d)
    pp = pl.Params(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in C['params'].items()})
    cache = config.SHAPES_WORK / NAME / 'exp_sims' / variant
    t0 = time.time()
    fields = calib.run_set(cfg, range(seed0, seed0 + nf), g0, pp, cache=cache, nj=jobs, log=lambda *a: None)
    T = calib.assemble(fields, g0, pp)
    raw = calib.summarize(T)
    cal = calib.summarize(T, C['table'])
    # residual m after the baseline table in custom S/N bins (weights as in the data)
    mm = calib.lookup(C['table'], T['snr'], T['size'])
    r = np.concatenate([T['r1'] / (1 + mm) - 1, T['r2'] / (1 + mm) - 1]); w = np.concatenate([T['w'], T['w']])
    snr = np.concatenate([T['snr'], T['snr']])
    rows = []
    for a, b in zip(BINS[:-1], BINS[1:]):
        s = (snr >= a) & (snr < b)
        m, e = calib._wmean_err(r[s], w[s], nboot=200)
        mr, er = calib._wmean_err((np.concatenate([T['r1'], T['r2']]) - 1)[s], w[s], nboot=100)
        rows.append(dict(lo=a, hi=b, n=int(s.sum() // 2), m_resid=float(m), err=float(e), m_raw=float(mr)))
    out = dict(variant=variant, cfg_mod={**VARIANTS.get(variant, {}), **(extra or {})}, nf=nf, n_obj=int(len(T['r1'])),
               m_raw_all=raw['m'], m_resid_all=cal['m'], rows=rows, seconds=time.time() - t0)
    res = json.load(open(OUT)) if OUT.exists() else {}
    res[variant if not extra else variant + json.dumps(extra)] = out
    json.dump(res, open(OUT, 'w'), indent=1)
    print(f'{variant}: n={out["n_obj"]} raw m {raw["m"][0]:+.3f}, residual after base table {cal["m"][0]:+.3f}+/-{cal["m"][1]:.3f}  ({out["seconds"]:.0f}s)')
    print('   S/N bins', ' '.join(f'{r_["lo"]:.0f}-{min(r_["hi"],999):.0f}: {r_["m_resid"]:+.3f}+/-{r_["err"]:.3f}' for r_ in rows))
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('variant'); ap.add_argument('--nf', type=int, default=8); ap.add_argument('--jobs', type=int, default=4)
    a = ap.parse_args()
    run(a.variant, a.nf, a.jobs)
