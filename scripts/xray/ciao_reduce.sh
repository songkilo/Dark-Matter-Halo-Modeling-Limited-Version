#!/usr/bin/env bash
# ciao_reduce.sh -- Chandra archive evt2 -> per-obsid analysis products for sb_profile_fit.py
#
# Run inside WSL with the CIAO conda env active:   conda activate ciao-4.18   (see docs/xray_pipeline.md)
#   bash scripts/xray/ciao_reduce.sh "Abell 1758"          # one cluster (name as in obsid_list_trim.csv)
#   bash scripts/xray/ciao_reduce.sh --all --prio 1        # every cluster with that prio (1 = no published gas)
#   bash scripts/xray/ciao_reduce.sh --all --prio 2        # validation set
# Env overrides: CHANDRA_RAW, CHANDRA_RED (default $DM_EXT/chandra{,_red}), BINSIZE (2), FORCE=1
#
# Per obsid -> $CHANDRA_RED/<slug>/<obsid>/ :
#   clean.evt          flare-cleaned evt2 (deflare, 0.5-7 keV light curve, 259.28 s bins)
#   0.5-2_thresh.img   counts image 0.5-2 keV   (fluximage, sky binsize $BINSIZE => ~0.98 arcsec/pix at 2)
#   0.5-2_thresh.expmap  exposure map, cm^2 s count/photon, effective energy 1.5 keV
#   bkg.img            blank-sky background image, scaled by 9.5-12 keV (particle) counts, same grid as the counts image
#   src.fits / ptsrc.reg   wavdetect list / ellipse regions (physical coords)
#   meta.txt           key=value (RA_TARG, DEC_TARG, DETNAM, exposures, bkg scale) ; DONE = completion flag
# Per cluster: $CHANDRA_RED/<slug>/merged/ (merge_obs, for viewing only; the fit does not need it, non-fatal).
# CIAO parameters below follow the CXC ahelp pages (CIAO 4.18: fluximage, deflare, blanksky, blanksky_image, wavdetect).
set -u
DM_EXT="${DM_EXT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/DM_external}"
RAW="${CHANDRA_RAW:-$DM_EXT/chandra}"
RED="${CHANDRA_RED:-$DM_EXT/chandra_red}"
BINSIZE="${BINSIZE:-2}"
LIST="$RAW/obsid_list_trim.csv"
EBAND="0.5:2:1.5"          # lo:hi:effective energy (keV) -> product label 0.5-2
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "${LOGF:-/dev/null}"; }
slug() { echo "$1" | sed -E 's/[^A-Za-z0-9.+-]+/_/g'; }
need() { command -v "$1" >/dev/null 2>&1 || { echo "ERROR: $1 not found. Activate the CIAO env first."; exit 2; }; }
for t in dmcopy dmextract deflare fluximage blanksky blanksky_image wavdetect dmkeypar; do need $t; done

reduce_obs() {   # cluster slug, obsid, detector (ACIS-I / ACIS-S)
  local cl="$1" obs="$2" det="$3"
  local in="$RAW/$obs" out="$RED/$cl/$obs"
  mkdir -p "$out"; LOGF="$out/reduce.log"
  if [ -f "$out/DONE" ] && [ "${FORCE:-0}" != 1 ]; then echo "[skip] $cl/$obs already done"; return 0; fi
  local evt bpix msk asols
  evt=$(ls "$in"/*evt2.fits.gz 2>/dev/null | head -1)
  bpix=$(ls "$in"/*bpix1.fits.gz 2>/dev/null | head -1)
  msk=$(ls "$in"/*msk1.fits.gz 2>/dev/null | head -1)
  asols=$(ls "$in"/*asol1.fits.gz 2>/dev/null)
  if [ -z "$evt" ] || [ -z "$bpix" ] || [ -z "$asols" ]; then log "SKIP $obs: missing evt2/bpix1/asol1 (download incomplete?)"; return 1; fi
  ls "$in"/*.part >/dev/null 2>&1 && log "WARN $obs: .part files present in $in (a partial download) - proceeding only if needed files are complete"
  [ -z "$msk" ] && { log "WARN $obs: no msk1, using maskfile=NONE (wrong exposure for sub-array data)"; msk=NONE; }
  # keep small calibration files with the reduced data (raw may be pruned before spec_T.sh)
  mkdir -p "$out/cal"; cp -f $asols "$bpix" "$out/cal/"; [ "$msk" != NONE ] && cp -f "$msk" "$out/cal/"
  ls "$in"/*pbk0.fits* >/dev/null 2>&1 && cp -f "$in"/*pbk0.fits* "$out/cal/"
  asols=$(ls "$out/cal"/*asol1.fits*); bpix=$(ls "$out/cal"/*bpix1.fits* | head -1)
  [ "$msk" != NONE ] && msk=$(ls "$out/cal"/*msk1.fits* | head -1)
  ls $asols | sed 's/$//' > "$out/asol.lis"
  local asol_arg="@$out/asol.lis"
  tmp="$out/tmp"; mkdir -p "$tmp"

  # ---- 1. deflare on 0.5-7 keV light curve (ACIS-I: chips 0-3; ACIS-S: S3 = chip 7)
  local ccd="0:3"; [ "$det" = "ACIS-S" ] && ccd="7"
  log "[1/6] deflare $obs ccd=$ccd"
  dmextract "$evt[energy=500:7000,ccd_id=$ccd][bin time=::259.28]" "$out/lc.fits" opt=ltc1 clobber=yes >>"$LOGF" 2>&1 \
    && rm -f "$out/flt.gti" && deflare "$out/lc.fits" "$out/flt.gti" method=clean nsigma=3 plot=no save="" verbose=1 >>"$LOGF" 2>&1 \
    && dmcopy "$evt[ccd_id=$ccd][@$out/flt.gti]" "$out/clean.evt" clobber=yes >>"$LOGF" 2>&1 || { log "FAIL deflare $obs"; return 1; }
  local lt0 lt1
  lt0=$(dmkeypar "$evt" LIVETIME echo+); lt1=$(dmkeypar "$out/clean.evt" LIVETIME echo+)
  log "    LIVETIME raw=$lt0 s  cleaned=$lt1 s"

  # ---- 2. counts image + exposure map (exposure-corrected products, photon/cm2/s units for expmap)
  log "[2/6] fluximage $EBAND binsize=$BINSIZE"
  fluximage "$out/clean.evt" "$out/" bands=$EBAND binsize=$BINSIZE asolfile="$asol_arg" badpixfile="$bpix" \
    maskfile="$msk" psfecf=0.393 units=default clobber=yes cleanup=yes verbose=1 >>"$LOGF" 2>&1 || { log "FAIL fluximage $obs"; return 1; }
  local img="$out/0.5-2_thresh.img" exp="$out/0.5-2_thresh.expmap" psf="$out/0.5-2_thresh.psfmap"
  [ -f "$img" ] && [ -f "$exp" ] || { log "FAIL fluximage outputs missing in $out (expected 0.5-2_thresh.img/.expmap)"; return 1; }

  # ---- 3. blank-sky background, particle-scaled by 9.5-12 keV counts, then reprojected image on the same grid
  log "[3/6] blanksky (scale by 9.5-12 keV) + blanksky_image"
  blanksky evtfile="$out/clean.evt" outfile="$out/blank.evt" asolfile="$asol_arg" weight_method=particle \
    bkgparams="[energy=9500:12000]" tmpdir="$tmp" clobber=yes verbose=1 >>"$LOGF" 2>&1 || { log "FAIL blanksky $obs"; return 1; }
  blanksky_image bkgfile="$out/blank.evt" outroot="$out/bkg" imgfile="$img" tmpdir="$tmp" clobber=yes verbose=1 >>"$LOGF" 2>&1 || { log "FAIL blanksky_image $obs"; return 1; }
  [ -f "$out/bkg_particle_bgnd.img" ] && cp "$out/bkg_particle_bgnd.img" "$out/bkg.img" || { log "FAIL: bkg_particle_bgnd.img missing"; return 1; }
  local bs; bs=$(dmkeypar "$out/blank.evt" BKGSCALE echo+ 2>/dev/null || echo NA)
  log "    BKGSCALE=$bs   (should be ~0.8-1.3; far from 1 => flare/hard-band contamination)"

  # ---- 4. point sources: wavdetect on the counts image with the PSF map (ECF 39.3% ~ 1 sigma)
  log "[4/6] wavdetect"
  local pargs=(); [ -f "$psf" ] && pargs=(psffile="$psf")
  wavdetect infile="$img" outfile="$out/src.fits" scellfile="$out/scell.fits" imagefile="$out/rec.fits" \
    defnbkgfile="$out/nbkg.fits" regfile="$out/ptsrc.reg" expfile="$exp" "${pargs[@]}" scales="1.0 2.0 4.0 8.0 16.0" \
    sigthresh=1e-6 ellsigma=4.0 clobber=yes >>"$LOGF" 2>&1 || { log "FAIL wavdetect $obs"; return 1; }
  log "    point-source regions: $(grep -ci -E '^(ellipse|circle)' "$out/ptsrc.reg") (cluster core/extended ones are filtered in the fitter)"

  # ---- 5. sanity numbers
  log "[5/6] checks"
  local nc ne
  nc=$(dmstat "$img" centroid=no 2>/dev/null | awk '/sum/ {print $2}' | head -1)
  log "    total counts in 0.5-2 image: ${nc:-NA}"
  # ---- 6. metadata for the python side
  log "[6/6] meta.txt"
  { echo "OBSID=$obs"; echo "DETNAM=$det"
    for k in RA_TARG DEC_TARG LIVETIME; do echo "$k=$(dmkeypar "$out/clean.evt" $k echo+)"; done
    echo "LIVETIME_RAW=$lt0"; echo "BKGSCALE=$bs"; echo "BINSIZE=$BINSIZE"; } > "$out/meta.txt"
  rm -rf "$tmp" "$out/lc.fits"
  touch "$out/DONE"; log "DONE $cl/$obs"
}

merge_cluster() {   # optional visual product
  local cl="$1"; local dirs=()
  for d in "$RED/$cl"/*/; do [ -f "$d/DONE" ] && dirs+=("$d/clean.evt"); done
  [ ${#dirs[@]} -lt 2 ] && return 0
  [ -f "$RED/$cl/merged/DONE" ] && [ "${FORCE:-0}" != 1 ] && return 0
  mkdir -p "$RED/$cl/merged"
  need merge_obs
  if merge_obs "$(IFS=,; echo "${dirs[*]}")" "$RED/$cl/merged/" bands=$EBAND binsize=$BINSIZE clobber=yes >"$RED/$cl/merged/merge.log" 2>&1
  then touch "$RED/$cl/merged/DONE"; echo "[merge] $cl ok (viewing only)"
  else echo "[merge] $cl FAILED (non-fatal; the fit works per obsid) see $RED/$cl/merged/merge.log"; fi
}

run_cluster() {
  local name="$1" cl; cl=$(slug "$name")
  # columns: cluster,obsid,instrument,grating,exposure_ks,offaxis,type,status,source,passes_filter,prio
  awk -F, -v n="$name" 'NR>1 && $1==n && $4=="NONE" {print $2","$3}' "$LIST" | while IFS=, read -r obs det; do
    reduce_obs "$cl" "$obs" "$det" || echo "[warn] $name obsid $obs failed (see $RED/$cl/$obs/reduce.log)"
  done
  merge_cluster "$cl"
}

if [ "${1:-}" = "--all" ]; then
  prio="${3:-1}"; [ "${2:-}" = "--prio" ] || prio=1
  awk -F, -v p="$prio" 'NR>1 && $11==p {print $1}' "$LIST" | sort -u | while IFS= read -r c; do run_cluster "$c"; done
elif [ -n "${1:-}" ]; then run_cluster "$1"
else sed -n 2,12p "$0"; exit 1; fi
