"""HSC-SSP PDR3 catalogue-query client (JSON job API used by hscSspQuery3.py).

Credentials: env HSC_USER / HSC_PASS, falling back to Windows HKCU Environment.
Never printed or logged.
Usage:
  python scripts/hsc_query.py --test
  python scripts/hsc_query.py --columns s19a_wide.photoz_v2_dnnz
  python scripts/hsc_query.py --sql "select ..." --out file.csv.gz
"""
import argparse, gzip, json, os, sys, time
import requests

API = 'https://hsc-release.mtk.nao.ac.jp/datasearch/api/catalog_jobs/'
CLIENT_VERSION = 20190924
RELEASE = 'pdr3'


def credentials():
    out = {}
    for k, name in (('account_name', 'HSC_USER'), ('password', 'HSC_PASS')):
        v = os.environ.get(name)
        if not v:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, 'Environment') as key:
                v = winreg.QueryValueEx(key, name)[0]
        out[k] = v
    return out


def _post(endpoint, payload, stream=False, retries=4):
    last = None
    for i in range(retries):
        try:
            r = requests.post(API + endpoint, json=payload, stream=stream, timeout=300)
            if r.status_code >= 500:
                raise RuntimeError(f'HTTP {r.status_code}')
            if r.status_code >= 400:
                raise ValueError(f'HTTP {r.status_code} {r.reason}')  # no retry, no body echo
            return r
        except (requests.RequestException, RuntimeError) as e:
            last = e
            time.sleep(5 * (i + 1))
    raise RuntimeError(f'{endpoint} failed after retries: {type(last).__name__}')


def run_query(sql, out_path, fmt='csv.gz', poll=5, release=RELEASE):
    """Submit sql, wait, download to out_path. Returns out_path."""
    cred = credentials()
    job = {'sql': sql, 'out_format': fmt,
           'release_version': release}
    r = _post('submit', {'credential': cred, 'catalog_job': job,
                         'nomail': True, 'skip_syntax_check': True,
                         'clientVersion': CLIENT_VERSION})
    jid = r.json()['id']
    while True:
        st = _post('status', {'credential': cred, 'id': jid}).json()
        if st['status'] == 'error':
            msg = str(st.get('error', ''))
            for v in cred.values():
                msg = msg.replace(v, '<redacted>')
            raise RuntimeError('job error: ' + msg[:300])
        if st['status'] == 'done':
            break
        time.sleep(poll)
    r = _post('download', {'credential': cred, 'id': jid}, stream=True)
    with open(out_path, 'wb') as f:
        for chunk in r.iter_content(1 << 20):
            f.write(chunk)
    try:
        _post('delete', {'credential': cred, 'id': jid})
    except Exception:
        pass
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test', action='store_true')
    ap.add_argument('--columns')
    ap.add_argument('--sql')
    ap.add_argument('--out', default='query_out.csv.gz')
    ap.add_argument('--fmt', default='csv.gz')
    a = ap.parse_args()
    if a.test:
        sql = ('select b.object_id, c.i_ra, c.i_dec, b.i_hsmshaperegauss_derived_weight '
               'from s19a_wide.weaklensing_hsm_regauss b join s19a_wide.meas c using (object_id) limit 10')
        run_query(sql, a.out, 'csv')
        print('test ok, lines:', sum(1 for _ in open(a.out, errors='replace')))
    elif a.columns:
        run_query(f'select * from {a.columns} limit 1', a.out, 'csv')
        print(open(a.out, errors='replace').read()[:3000])
    elif a.sql:
        run_query(a.sql, a.out, a.fmt)
        print('saved', a.out)


if __name__ == '__main__':
    main()
