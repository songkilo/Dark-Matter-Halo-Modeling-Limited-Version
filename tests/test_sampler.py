"""The sampler used by every fit (mf.sampler) must reproduce a known distribution: Gaussian widths in 4, 6 and 8 dimensions and a truncated Gaussian; no script may use DESnookerMove
(emcee 3.1.6: a unit Gaussian in 6 dimensions comes out with width 0.82). Run: DM_V2=1 python tests/test_sampler.py"""
import sys, pathlib, re, os
os.environ.setdefault('DM_V2', '1'); R = pathlib.Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R / 'scripts/analysis/wlsl_hse'))
import numpy as np, acc_lib, mf
class G:
    def __init__(self, k, cut=False): self.k = k; self.sd = np.logspace(-1, 1, k); self.cut = cut
    def lp(self, x): return -np.inf if self.cut and x[0] < 0 else -0.5 * float(((x / self.sd) ** 2).sum())
def width(k, cut, seed):
    h = G(k, cut); p0 = np.random.default_rng(seed).normal(size=(40, k)) * h.sd; p0[:, 0] = np.abs(p0[:, 0]) if cut else p0[:, 0]
    s = mf.sampler(h, 40, seed); s.run_mcmc(p0, 12000); return s.get_chain(discard=1500, flat=True) / h.sd
def main():
    bad = 0
    for k in (4, 6, 8):
        r = np.mean([width(k, False, s).std(0).mean() for s in (1, 2)]); ok = abs(r - 1) < 0.015; bad += not ok; print(k, 'dimensions: width / true width %.3f' % r, 'ok' if ok else 'FAIL')
    x = np.concatenate([width(6, True, s)[:, 0] for s in (1, 2)]); r = x.mean() / np.sqrt(2 / np.pi); ok = abs(r - 1) < 0.03; bad += not ok; print('truncated Gaussian: mean / true mean %.3f' % r, 'ok' if ok else 'FAIL')
    use = [p.relative_to(R).as_posix() for p in (R / 'scripts').rglob('*.py') if re.search(r'moves\.DESnookerMove\(', p.read_text(encoding='utf8', errors='replace'))]; print('scripts using DESnookerMove:', use); bad += bool(use)
    print('FAILED' if bad else 'sampler tests passed'); return bad
if __name__ == '__main__': sys.exit(1 if main() else 0)
