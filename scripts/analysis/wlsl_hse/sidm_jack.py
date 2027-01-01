"""Leave-one-cluster-out SIDM limits of the baseline joint fit (settings of audit_fits.sidm_task).  python sidm_jack.py run | sum"""
import sys, json, numpy as np, acc_lib as A
sys.path.insert(0, str(A.ROOT / 'scripts/analysis/robustness')); sys.path.insert(0, str(A.ROOT / 'scripts/analysis/sidm'))
O = A.ROOT / 'outputs/analysis/robustness'
if __name__ == '__main__':
    if sys.argv[1] == 'run':
        import audit_fits as AF, lib
        for i, n in enumerate(lib.sl_clusters()):
            if not (O / f'sjack_{i}_sidm.json').exists(): AF.sidm_task(f'sjack_{i}', keep_fn=lambda D, n=n: np.array([x != n for x in D.names]))
    else:
        import lib
        N = lib.sl_clusters(); R = {n: json.load(open(O / f'sjack_{i}_sidm.json')) for i, n in enumerate(N) if (O / f'sjack_{i}_sidm.json').exists()}
        b = json.load(open(A.ROOT / 'outputs/analysis/sidm/realX_base.json'))['ul95']; assert all(r['N'] == 19 for r in R.values())
        for n, r in sorted(R.items(), key=lambda t: t[1]['ul95']): print(f"{n:18s} {r['ul95']:.3f}  lin {r['ul95_linprior']:.3f}  rhat {r['rhat_max']:.3f}")
        json.dump(dict(base=b, ul95={n: r['ul95'] for n, r in R.items()}, rhat=max(r['rhat_max'] for r in R.values())), open(O / 'sjack_summary.json', 'w'), indent=1); print(len(R), 'of 20; baseline', round(b, 3))
