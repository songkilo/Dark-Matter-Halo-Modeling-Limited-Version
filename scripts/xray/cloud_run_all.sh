#!/usr/bin/env bash
# cloud_run_all.sh -- whole X-ray chain per cluster in a cloud Linux box (Codespaces / Colab), resumable.
#   bash scripts/xray/cloud_run_all.sh                 # prio 2 (validation, published gas) first, then prio 1
#   bash scripts/xray/cloud_run_all.sh --prio 2        # only one prio
#   bash scripts/xray/cloud_run_all.sh --cluster "Abell 383"
# Per cluster: cloud_fetch -> ciao_reduce -> spec_T -> fit_T -> run_cluster (SB beta fit) -> prune big files.
# Resumable: marker outputs/xray/.cloud_done/<slug>; FORCE=1 redoes. Logs: outputs/logs/xray_<slug>.log and xray_run_all.log.
# Env: CHANDRA_RAW / CHANDRA_RED (defaults /workspaces/chandra_data/{raw,red}), KEEP_RAW=1 keeps raw files.
# Raw obsid folders of a cluster are deleted right after its reduction (peak disk = one cluster of raw + reduced products);
# the big reduced event files (clean.evt, blank.evt) are deleted after the fits; images, exposure maps, spectra (small) stay.
# Output CSVs: outputs/xray/gas_fits.csv, T_fits.csv, validation.csv (written after the prio-2 pass).
set -u
REPO="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$REPO" || exit 1
export CHANDRA_RAW="${CHANDRA_RAW:-/workspaces/chandra_data/raw}" CHANDRA_RED="${CHANDRA_RED:-/workspaces/chandra_data/red}"
LISTCSV="data/xray/chandra_obsids.csv"
mkdir -p outputs/logs outputs/xray/.cloud_done "$CHANDRA_RAW" "$CHANDRA_RED"
MASTER=outputs/logs/xray_run_all.log
say() { echo "[$(date '+%F %T')] $*" | tee -a "$MASTER"; }
slug() { echo "$1" | sed -E 's/[^A-Za-z0-9.+-]+/_/g'; }
command -v dmcopy >/dev/null || { echo "CIAO not active: run 'conda activate ciao-4.18'"; exit 2; }

PRIOS="2 1"; ONE=""
while [ $# -gt 0 ]; do
  case "$1" in
    --prio) PRIOS="$2"; shift 2;;
    --cluster) ONE="$2"; shift 2;;
    *) echo "unknown arg $1"; exit 1;;
  esac
done

# the scripts read the list from $CHANDRA_RAW/obsid_list_trim.csv
cp "$LISTCSV" "$CHANDRA_RAW/obsid_list_trim.csv"
if [ ! -f outputs/xray/emissivity_grid.csv ]; then
  say "building emissivity grid"; bash scripts/xray/make_response.sh >>"$MASTER" 2>&1 || say "WARN emissivity grid failed"
fi

prune_raw() {   # delete raw obsid folders of one cluster
  local name="$1" o
  [ "${KEEP_RAW:-0}" = 1 ] && return 0
  for o in $(awk -F, -v n="$name" 'NR>1 && $1==n {print $2}' "$LISTCSV" | sort -u); do
    case "$o" in ''|*[!0-9]*) continue;; esac
    find "$CHANDRA_RAW/$o" -delete 2>/dev/null
  done
  return 0
}

process() {
  local name="$1" cl LOG rc; cl=$(slug "$name"); LOG="outputs/logs/xray_${cl}.log"
  if [ -f "outputs/xray/.cloud_done/$cl" ] && [ "${FORCE:-0}" != 1 ]; then say "skip $name (done)"; return 0; fi
  say "START $name"
  (
    python scripts/xray/cloud_fetch.py "$name" &&
    bash scripts/xray/ciao_reduce.sh "$name" &&
    prune_raw "$name" &&
    bash scripts/xray/spec_T.sh "$name" &&
    python scripts/xray/fit_T.py "$name" &&
    python scripts/xray/run_cluster.py "$name"
  ) >>"$LOG" 2>&1 </dev/null
  rc=$?
  # ciao_reduce.sh returns 0 even if an obsid failed: require at least one DONE flag
  if [ $rc -eq 0 ] && ls "$CHANDRA_RED/$cl"/*/DONE >/dev/null 2>&1; then
    touch "outputs/xray/.cloud_done/$cl"
    find "$CHANDRA_RED/$cl" \( -name clean.evt -o -name blank.evt \) -delete
    say "DONE $name"
  else
    say "FAILED $name (rc=$rc, see $LOG); retried on next run"
  fi
  say "disk free: $(df -h "$CHANDRA_RED" | awk 'NR==2{print $4}')"
}

for p in $PRIOS; do
  if [ -n "$ONE" ]; then process "$ONE"; break; fi
  while IFS= read -r c; do process "$c"; done < <(awk -F, -v p="$p" 'NR>1 && $11==p && $4=="NONE" {print $1}' "$LISTCSV" | awk '!s[$0]++')
  if [ "$p" = 2 ]; then python scripts/xray/run_cluster.py --validate >>"$MASTER" 2>&1 || say "WARN validate failed"; fi
done
say "ALL FINISHED. Results: outputs/xray/*.csv"
