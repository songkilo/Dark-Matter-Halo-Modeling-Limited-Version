"""Download public SL kappa maps (FF lens-model archive + CLASH Zitrin/others) to DM_external/sl_models/<cluster>/<team>.fits (latest version per team); threaded, resumable."""
import re, sys, requests, pathlib
from concurrent.futures import ThreadPoolExecutor
R = pathlib.Path(__file__).resolve().parents[3]; OUT = R / 'DM_external/sl_models'
FF = 'https://archive.stsci.edu/pub/hlsp/frontier/{c}/models/'; CL = 'https://archive.stsci.edu/pub/hlsp/clash/{c}/models/'
PREF = ['zitrin-ltm-gauss', 'cats', 'glafic', 'sharon', 'williams', 'diego', 'bradac', 'keeton']
def ls(u):
    for _ in range(3):
        try: t = requests.get(u, timeout=40).text; break
        except Exception: t = None
    if t is None: return []
    return [h for h in re.findall(r'href="([^?"/][^"]*/?)"', t) if not h.startswith('http')]
def vkey(v): return [int(x) if x.isdigit() else 0 for x in re.findall(r'\d+', v)] or [0]
def kap(u): return [f for f in ls(u) if f.endswith('kappa.fits') and 'err' not in f and 'sigma' not in f]
def dl(task):
    cl, team, u, f = task; d = OUT / cl; d.mkdir(parents=True, exist_ok=True); o = d / f'{team}.fits'
    if o.exists(): return
    for _ in range(5):
        try:
            with requests.get(u + f, timeout=(20, 90), stream=True) as r:
                with open(str(o) + '.part', 'wb') as fh:
                    for ch in r.iter_content(1 << 20): fh.write(ch)
            pathlib.Path(str(o) + '.part').replace(o); print(cl, team, f, o.stat().st_size // 1024, 'kB', flush=True); return
        except Exception as e: print('retry', cl, team, type(e).__name__, flush=True)
def findtasks():
    T = []
    ff = {'A2744': 'abell2744', 'A370': 'abell370', 'M0416': 'macs0416', 'M0717': 'macs0717', 'M1149': 'macs1149'}
    cl = {'A209': 'a209', 'A383': 'a383', 'M1206': 'macs1206', 'M0647': 'macs0647', 'M1423': 'macs1423'}
    for k, c in ff.items():
        b = FF.format(c=c); have = [x[:-1] for x in ls(b) if x.endswith('/')]
        for t in [p for p in PREF if p in have]:
            vs = sorted([v for v in ls(b + t + '/') if v.endswith('/') and v.startswith('v')], key=vkey)
            for v in vs[::-1]:
                f = kap(b + t + '/' + v)
                if f: T.append((k, t + '_' + v[:-1], b + t + '/' + v, f[0])); break
    for k, c in cl.items():
        b = CL.format(c=c)
        for t in [x for x in ls(b) if x.endswith('/') and x == x.lower()]:
            for sub in [''] + [s for s in ls(b + t) if s.endswith('/') and not s.startswith('v')]:
                vs = sorted([v for v in ls(b + t + sub) if v.endswith('/') and v.startswith('v')], key=vkey)
                for u in [b + t + sub + v for v in vs[::-1]] + [b + t + sub]:
                    f = kap(u)
                    if f: T.append((k, (t + sub).strip('/').replace('/', '_') + '_' + u.rstrip('/').split('/')[-1] if u.rstrip('/').split('/')[-1].startswith('v') else (t + sub).strip('/').replace('/', '_'), u, f[0])); break
    return T
if __name__ == '__main__':
    T = findtasks(); print(len(T), 'maps', flush=True)
    with ThreadPoolExecutor(8) as ex: list(ex.map(dl, T))
