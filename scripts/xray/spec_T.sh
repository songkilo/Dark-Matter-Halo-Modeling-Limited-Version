#!/usr/bin/env bash
# spec_T.sh -- per cluster, per obsid: source spectrum + weighted ARF/RMF + blank-sky background spectrum in an annulus.
#
# Run in WSL with the CIAO env active, AFTER ciao_reduce.sh (uses clean.evt, blank.evt, ptsrc.reg, DONE flag):
#   bash scripts/xray/spec_T.sh "Abell 1758"
#   bash scripts/xray/spec_T.sh --all [--prio N]      # every cluster in obsid_list_trim.csv (optionally only that prio)
# Env: CHANDRA_RAW, CHANDRA_RED (as ciao_reduce.sh), RIN_KPC (70), ROUT_KPC (500), FORCE=1
#
# Aperture: physical 70-500 kpc annulus (Planck18) around the coverage-csv position (scripts/xray/spec_geom.py). R500 is unknown
# (no mass assumed), so a fixed physical annulus is used: it excludes the cool core / AGN (<70 kpc) and stays inside ACIS-I for z>~0.2.
# Point sources: compact (<8") wavdetect regions from ciao_reduce.sh are excluded.
# Background: the blank-sky events blank.evt (already reprojected to this obsid's aspect and particle-scaled by 9.5-12 keV counts in
# ciao_reduce.sh) are extracted in the SAME sky annulus. A local source-free annulus was rejected: at z~0.2-0.5 the cluster fills
# ACIS-I, so no cluster-free area exists, and ACIS-S chips are mostly off-field. Cosmic-ray/sky residual (soft Galactic + CXB
# differences) is not modelled here; fit_T.py uses wstat so the background spectrum is treated as Poisson, and the 0.5-7 keV band is used.
# blanksky writes the scaled EXPOSURE into blank.evt, so specextract's exposure-ratio background scaling (BACKSCAL*EXPOSURE) is the
# particle-scaled one; the script logs BKGSCALE and both exposures for checking.
# Output per obsid -> $CHANDRA_RED/<slug>/<obsid>/spec/ : src.pi, src.arf, src.rmf, src_bkg.pi (specextract root "src"), annulus.reg,
# excl.reg, spec.log, SPEC_DONE (skip flag).
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
DM_EXT="${DM_EXT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/DM_external}"
RAW="${CHANDRA_RAW:-$DM_EXT/chandra}"
RED="${CHANDRA_RED:-$DM_EXT/chandra_red}"
RIN_KPC="${RIN_KPC:-70}"; ROUT_KPC="${ROUT_KPC:-500}"
LIST="$RAW/obsid_list_trim.csv"
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "${LOGF:-/dev/null}"; }
slug() { echo "$1" | sed -E 's/[^A-Za-z0-9.+-]+/_/g'; }
need() { command -v "$1" >/dev/null 2>&1 || { echo "ERROR: $1 not found. Activate the CIAO env first."; exit 2; }; }
for t in specextract dmcopy dmkeypar dmstat python; do need $t; done

spec_obs() {   # cluster name, slug, obsid
  local name="$1" cl="$2" obs="$3" d="$RED/$2/$3"
  local out="$d/spec"
  [ -f "$d/DONE" ] || { echo "[skip] $name/$obs: not reduced (run ciao_reduce.sh)"; return 1; }
  mkdir -p "$out"; LOGF="$out/spec.log"
  if [ -f "$out/SPEC_DONE" ] && [ "${FORCE:-0}" != 1 ]; then echo "[skip] $cl/$obs spectrum already done"; return 0; fi
  [ -f "$d/blank.evt" ] || { log "FAIL $obs: blank.evt missing"; return 1; }
  local par ra dec z rin rout
  par=$(python "$HERE/spec_geom.py" params "$name" --meta "$d/meta.txt" --rin-kpc "$RIN_KPC" --rout-kpc "$ROUT_KPC") || { log "FAIL $obs: no coordinates/z for $name"; return 1; }
  read -r ra dec z rin rout <<<"$par"
  log "annulus ${RIN_KPC}-${ROUT_KPC} kpc = ${rin}-${rout} arcsec at z=$z, centre $ra $dec"
  echo "annulus(${ra}d,${dec}d,${rin}\",${rout}\")" > "$out/annulus.reg"
  local nex; nex=$(python "$HERE/spec_geom.py" excl "$d/ptsrc.reg" "$out/excl.reg") || { log "FAIL $obs: excl.reg"; return 1; }
  log "excluding $nex compact point sources"
  # DM can't mix [exclude ...] and [sky=...] in one filter: drop point sources into temp files first
  local se="$d/clean.evt" sb="$d/blank.evt"
  if [ "$nex" -gt 0 ]; then
    dmcopy "$d/clean.evt[exclude sky=region($out/excl.reg)]" "$out/x_src.evt" clobber=yes >>"$LOGF" 2>&1       && dmcopy "$d/blank.evt[exclude sky=region($out/excl.reg)]" "$out/x_bkg.evt" clobber=yes >>"$LOGF" 2>&1 || { log "FAIL $obs: point-source exclusion"; return 1; }
    se="$out/x_src.evt"; sb="$out/x_bkg.evt"
  fi
  local evt="$se[sky=region($out/annulus.reg)]" bkg="$sb[sky=region($out/annulus.reg)]"
  # sanity: counts in the aperture; very few => nothing useful (annulus off the chips)
  dmcopy "$evt[energy=500:7000]" "$out/tmp_src.evt" clobber=yes >>"$LOGF" 2>&1 || { log "FAIL $obs: dmcopy annulus"; return 1; }
  local n; n=$(dmlist "$out/tmp_src.evt" counts 2>/dev/null | tr -d " " || echo 0); rm -f "$out/tmp_src.evt"
  log "events 0.5-7 keV in aperture: $n"
  if [ "${n:-0}" -lt 50 ]; then log "SKIP $obs: <50 events in the annulus (off-chip?)"; rm -f "$out/x_src.evt" "$out/x_bkg.evt"; touch "$out/SPEC_DONE_EMPTY"; return 1; fi
  # weighted ARF/RMF (extended source: weight=yes, correctpsf=no); background from blank sky, no separate bkg response (same aspect)
  # calibration side files: event headers name them without a path, so pass raw-dir paths explicitly
  local bpix msk pbk
  bpix=$(ls "$d/cal"/*bpix1.fits* "$RAW/$obs"/*bpix1.fits* 2>/dev/null | head -1); msk=$(ls "$d/cal"/*msk1.fits* "$RAW/$obs"/*msk1.fits* 2>/dev/null | head -1)
  pbk=$(ls "$d/cal"/*pbk0.fits* "$RAW/$obs"/*pbk0.fits* 2>/dev/null | head -1)
  [ -n "$bpix" ] || { log "FAIL $obs: bpix1 not found in $d/cal or $RAW/$obs"; return 1; }
  specextract infile="$evt" outroot="$out/src" bkgfile="$bkg" asp="@$d/asol.lis" weight=yes correctpsf=no \
    badpixfile="$bpix" mskfile="${msk:-NONE}" dafile=CALDB \
    grouptype=NONE binspec=NONE bkgresp=no clobber=yes verbose=1 >>"$LOGF" 2>&1 || { log "FAIL specextract $obs"; return 1; }
  [ -f "$out/src.pi" ] && [ -f "$out/src.arf" ] && [ -f "$out/src.rmf" ] && [ -f "$out/src_bkg.pi" ] || { log "FAIL $obs: specextract outputs missing"; return 1; }
  # blanksky writes per-chip BKGSCALn = (src 9.5-12 keV counts)/(blank 9.5-12 keV counts), i.e. it already contains the
  # exposure ratio: scaled bkg = blank counts * BKGSCAL  ->  set EXPOSURE_bkg = EXPOSURE_src / <BKGSCALn> (same BACKSCAL)
  local bs="" k v bexp
  for k in 0 1 2 3 4 5 6 7 8 9; do v=$(dmkeypar "$d/blank.evt[EVENTS]" BKGSCAL$k echo+ 2>/dev/null) && [ -n "$v" ] && bs="$bs $v"; done
  [ -n "$bs" ] || { log "FAIL $obs: no BKGSCALn keywords in blank.evt"; return 1; }
  bs=$(echo $bs | awk '{s=0; for(i=1;i<=NF;i++) s+=$i; printf "%.6g", s/NF}')
  bexp=$(dmkeypar "$out/src_bkg.pi" EXPOSURE echo+)
  dmhedit "$out/src_bkg.pi" filelist=none operation=add key=EXPOSURE value=$(awk -v e="$(dmkeypar "$out/src.pi" EXPOSURE echo+)" -v s="$bs" 'BEGIN{printf "%.6f", e/s}') >>"$LOGF" 2>&1
  dmhedit "$out/src_bkg.pi" filelist=none operation=add key=AREASCAL value=1.0 >>"$LOGF" 2>&1   # blanksky set AREASCAL=1/BKGSCAL: would double-apply the scaling
  dmhedit "$out/src_bkg.pi" filelist=none operation=add key=BKGSCAL_APPLIED value="$bs" >>"$LOGF" 2>&1
  log "EXPOSURE src=$(dmkeypar "$out/src.pi" EXPOSURE echo+) bkg=$(dmkeypar "$out/src_bkg.pi" EXPOSURE echo+) (= src/BKGSCAL $bs; raw blank $bexp)"
  log "BACKSCAL src=$(dmkeypar "$out/src.pi" BACKSCAL echo+) bkg=$(dmkeypar "$out/src_bkg.pi" BACKSCAL echo+)"
  rm -f "$out/x_src.evt" "$out/x_bkg.evt"
  touch "$out/SPEC_DONE"; log "DONE $cl/$obs"
}

run_cluster() {
  local name="$1" cl; cl=$(slug "$name")
  awk -F, -v n="$name" 'NR>1 && $1==n && $4=="NONE" {print $2}' "$LIST" | while read -r obs; do
    spec_obs "$name" "$cl" "$obs" || echo "[warn] $name obsid $obs failed (see $RED/$cl/$obs/spec/spec.log)"
  done
}

if [ "${1:-}" = "--all" ]; then
  if [ "${2:-}" = "--prio" ]; then awk -F, -v p="${3:-1}" 'NR>1 && $11==p {print $1}' "$LIST"; else awk -F, 'NR>1 {print $1}' "$LIST"; fi \
    | sort -u | while IFS= read -r c; do run_cluster "$c"; done
elif [ -n "${1:-}" ]; then run_cluster "$1"
else sed -n 2,6p "$0"; exit 1; fi
