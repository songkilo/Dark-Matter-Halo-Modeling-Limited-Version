#!/bin/bash
# usage: run_own.sh <cluster> <jobs>  -- mosaic must exist; run -> calibrate -> re-merge with table -> analyze (no-photo-z magnitude background)
cd "$(dirname "$0")/../.."
C="$1"; J="${2:-6}"
until [ -f "${DM_EXT:-../DM_external}/shapes_work/mosaics/$C.json" ]; do sleep 10; done
[ -f "outputs/shapes/${C}_summary.json" ] || python -W ignore scripts/shapes/run_cluster.py "$C" --jobs "$J" || exit 1
python -W ignore scripts/shapes/calibrate.py "$C" --jobs "$J" || exit 2
python -W ignore scripts/shapes/run_cluster.py "$C" --jobs "$J" || exit 3
python -W ignore scripts/shapes/analyze_cluster.py "$C" || exit 4
