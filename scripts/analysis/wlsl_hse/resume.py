"""Resume an interrupted mock job: repetitions already in its CSV are kept if the file is newer than the START marker of the current rerun (every repetition has its own seed, so results do not depend on the interruption)."""
import os, pathlib, pandas as pd
def rows(path):
    r = os.environ.get('RERUN'); s = pathlib.Path(__file__).resolve().parents[3] / f'outputs/logs/{r}/START'; path = pathlib.Path(path)
    if not r or not s.exists() or not path.exists() or path.stat().st_mtime < s.stat().st_mtime: return []
    try: d = pd.read_csv(path)
    except Exception: return []                                     # file cut off while being written: start again
    return d.dropna(subset=['rep']).drop_duplicates('rep').to_dict('records')
def todo(rows, r0, r1): h = {int(x['rep']) for x in rows}; return [k for k in range(r0, r1) if k not in h]
