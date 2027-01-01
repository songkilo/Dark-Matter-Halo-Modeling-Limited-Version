"""Fetch extra-band CFHT MegaPipe science cutouts (g,r,i,z,u) matching the own-shape mosaic footprint -> DM_external/own_imaging_bands/<cl>/<band>/
   python scripts/shapes/fetch_bands.py <cl> [--bands g r i] [--plan]   (reuses DM_external/scripts_dl/fetch_own_imaging.py helpers)"""
import argparse, sys, math
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / 'scripts'))
import config
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fetch_own_imaging as F
from shapes import clusters
OUT = config.SHAPES_WORK.parent / 'own_imaging_bands'

def main(cl, bands, plan):
    o = clusters.OWN[cl]; r_deg = o['half_arcmin'] * 1.05 / 60 * math.sqrt(2)
    planes = F.caom_planes(o['ra'], o['dec'], round(r_deg, 4)); tot = 0
    for b in bands:
        tiles = [p for p in planes.values() if F.band_letter(p['band']) == b and p['sci']]
        print(cl, b, 'tiles', len(tiles), 'texp', sorted(round(t['texp']) for t in tiles)[-6:], flush=True)
        for t in tiles:
            tl = F.Tile(t['sci'], F.fetch_header(t['sci'])); box = tl.box(o['ra'], o['dec'], o['half_arcmin'] * 1.05 / 60)
            if box is None: continue
            x1, x2, y1, y2 = box; tot += (x2 - x1 + 1) * (y2 - y1 + 1) * 4
            if plan: continue
            d = OUT / cl / b; d.mkdir(parents=True, exist_ok=True)
            sz, st = F.download(t['sci'], box, str(d / f'{t["sci"]}_x{x1}-{x2}_y{y1}-{y2}.fits'), x2 - x1 + 1, y2 - y1 + 1)
            print('  ', t['sci'], st, round(sz / 1e6), 'MB', flush=True)
    print(cl, 'est GB', round(tot / 1e9, 2))

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cluster'); ap.add_argument('--bands', nargs='+', default=['g', 'i']); ap.add_argument('--plan', action='store_true')
    a = ap.parse_args(); main(a.cluster, a.bands, a.plan)
