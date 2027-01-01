#!/usr/bin/env python3
"""Fetch the lean Chandra file set (evt2, asol1, bpix1, fov1, msk1, mtl1, flt1) for one cluster or obsid from the CXC archive.

  python scripts/xray/cloud_fetch.py "Abell 1758"            # all obsids of that cluster in data/xray/chandra_obsids.csv
  python scripts/xray/cloud_fetch.py --obsid 15538
  python scripts/xray/cloud_fetch.py --all [--prio 2]
Resumable (.part files, Range requests, size check). Same file set / source as download_chandra_trim.py.
Destination: $CHANDRA_RAW (default /workspaces/chandra_data/raw), outside the repo. The CSV is also copied there as
obsid_list_trim.csv because ciao_reduce.sh / spec_T.sh / run_cluster.py read it from $CHANDRA_RAW.
"""
import argparse, csv, os, re, shutil, sys, time
from pathlib import Path
import requests

B = "https://cxc.cfa.harvard.edu/cdaftp/byobsid/"
KEEP = re.compile(r"_(evt2|asol1|bpix1|fov1|msk1|mtl1|flt1)\.fits\.gz$")
UA = {"User-Agent": "research-data-download/1.0", "Accept-Encoding": "identity"}
LIST = Path(__file__).resolve().parents[2] / "data" / "xray" / "chandra_obsids.csv"
RAW = Path(os.environ.get("CHANDRA_RAW", "/workspaces/chandra_data/raw"))


def retry(fn, what, tries=4):
    for k in range(tries):
        try:
            return fn()
        except Exception as e:
            w = 5 * 3 ** k
            print(f"RETRY {what} {k+1} {type(e).__name__}: {str(e)[:100]} wait {w}s", flush=True)
            time.sleep(w)
    return None


def listing(obsid):
    out = []
    for sub in ("primary/", "secondary/"):
        def g(sub=sub):
            r = requests.get(f"{B}{obsid % 10}/{obsid}/{sub}", headers=UA, timeout=60)
            r.raise_for_status()
            return re.findall(r'<a href="([^"]+)"', r.text)
        hrefs = retry(g, f"list {obsid}/{sub}")
        if hrefs is None:
            return None
        out += [(sub, h) for h in hrefs if KEEP.search(h)]
    return out


def remote_size(url):
    def f():
        r = requests.head(url, headers=UA, timeout=60, allow_redirects=True)
        r.raise_for_status()
        return int(r.headers["Content-Length"])
    return retry(f, f"HEAD {url[-40:]}")


def fetch(url, dest, expect):
    part = str(dest) + ".part"
    start = os.path.getsize(part) if os.path.exists(part) else 0
    if start > expect:
        os.remove(part); start = 0
    h = dict(UA)
    if 0 < start < expect:
        h["Range"] = f"bytes={start}-"
    mode = "ab" if start and "Range" in h else "wb"
    with requests.get(url, headers=h, stream=True, timeout=120) as r:
        if r.status_code != 416:
            r.raise_for_status()
            if r.status_code == 200:
                mode = "wb"
            r.raw.decode_content = False
            with open(part, mode) as f:
                while True:
                    c = r.raw.read(1 << 20)
                    if not c:
                        break
                    f.write(c)
    if os.path.getsize(part) != expect:
        raise IOError("size mismatch")
    os.replace(part, dest)


def get_obsid(obsid):
    files = listing(obsid)
    if not files:
        print(f"FAIL {obsid} listing"); return False
    d = RAW / str(obsid); d.mkdir(parents=True, exist_ok=True)
    for sub, name in files:          # same ordering as the listing (primary first)
        url = f"{B}{obsid % 10}/{obsid}/{sub}{name}"; dest = d / name
        exp = remote_size(url)
        if exp is None:
            return False
        if dest.exists() and dest.stat().st_size == exp:
            continue
        retry(lambda: fetch(url, dest, exp), f"GET {obsid}/{name}")
        if not (dest.exists() and dest.stat().st_size == exp):
            print(f"FAIL {obsid}/{name}"); return False
        time.sleep(0.5)
    print(f"OK {obsid} ({len(files)} files)", flush=True)
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cluster", nargs="?"); ap.add_argument("--obsid", type=int)
    ap.add_argument("--all", action="store_true"); ap.add_argument("--prio", type=int)
    ap.add_argument("--list", default=str(LIST))
    a = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(a.list, RAW / "obsid_list_trim.csv")
    rows = [r for r in csv.DictReader(open(a.list, encoding="utf-8"))
            if r["obsid"] and r["instrument"] != "NOT_IN_CHANMASTER" and r["grating"] == "NONE"]
    if a.obsid:
        ids = [a.obsid]
    elif a.cluster:
        ids = [int(r["obsid"]) for r in rows if r["cluster"] == a.cluster]
    elif a.all:
        ids = [int(r["obsid"]) for r in rows if a.prio is None or int(r["prio"]) == a.prio]
    else:
        ap.error("give a cluster, --obsid or --all")
    ids = list(dict.fromkeys(ids))
    if not ids:
        print("no obsids selected"); return 1
    bad = [o for o in ids if not get_obsid(o)]
    if bad:
        print("FAILED", bad); return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
