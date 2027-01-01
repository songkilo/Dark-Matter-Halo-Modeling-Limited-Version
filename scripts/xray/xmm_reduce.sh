#!/usr/bin/env bash
# xmm_reduce.sh -- minimal XMM-Newton EPIC-pn reduction for one cluster (all its public pn obsids in data/xray/xmm_obsids.csv).
#   bash scripts/xray/xmm_reduce.sh "Cl0024"            # needs SAS (setsas) + HEASARC mirror access
# Env: SAS_SETUP (path to setsas.sh), XMM_CCF (CCF dir, default /tmp/ccf), XMM_WORK (default /tmp/xmm_work), XMM_RED (default /tmp/xmm_red)
# Output per obsid: $XMM_RED/<slug>/<obsid>/{0.5-2_thresh.img,0.5-2_thresh.expmap(seconds, vignetted),bkg.img(=0),ptsrc.reg,meta.txt,onaxis.arf,DONE}
# Design choices (see docs/cloud_xray.md): pn only (largest area, one response; MOS-only obsids skipped); ODFs from the HEASARC mirror
# (NXSA is 503); flares: PI 10-12 keV, PATTERN 0 light curve, 100 s bins, cut = median + 3 sigma; point sources: eboxdetect on the
# 0.5-2 keV image (circle 30 arcsec, never inside 30 arcsec of the cluster core: done in the fitter); background: none in bkg.img --
# the profile fit carries a free constant sky+particle level c (cluster fit radius <= ~1 Mpc << FOV, so the vignetting difference between
# particle and sky background across the fit region is small, a few %). Exposure map is converted to cm^2 s count/photon by xmm_expconv.py.
set -u
NAME="$1"
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
XMM_CCF="${XMM_CCF:-/tmp/ccf}"; W0="${XMM_WORK:-/tmp/xmm_work}"; RED="${XMM_RED:-/tmp/xmm_red}"
SLUG=$(echo "$NAME" | sed -E 's/[^A-Za-z0-9.+-]+/_/g')
# shellcheck disable=SC1090
set +u; source "${SAS_SETUP:?set SAS_SETUP=/path/to/setsas.sh}"; set -u
export SAS_CCFPATH="$XMM_CCF"
BASE=https://heasarc.gsfc.nasa.gov/FTP/xmm/data/rev0
OBS=$(awk -F, -v n="$NAME" 'NR>1 && $1==n && $4 ~ /EPIC-pn/ {print $5","$3","$2}' "$REPO/data/xray/xmm_obsids.csv" | sort -t, -k1,1n -k2,2nr | head -n "${XMM_MAXOBS:-2}" | cut -d, -f3)   # most on-axis, then longest; cap XMM_MAXOBS (default 2)
for o in $OBS; do
  OUT="$RED/$SLUG/$o"; [ -f "$OUT/DONE" ] && { echo "skip $o"; continue; }
  W="$W0/$o"; rm -rf "$W"; mkdir -p "$W/odf" "$OUT"; cd "$W/odf" || exit 1
  # ODF: all files except OM and RGS science files (not needed)
  curl -sS "$BASE/$o/ODF/" | grep -oE 'href="[^"]+\.(FIT|TXT|ASC|SAS)[^"]*"' | cut -d'"' -f2 | grep -vE '_(OM|R1|R2)|_M[12]S[0-9]+IME' | \
    xargs -P4 -I{} curl -sSO "$BASE/$o/ODF/{}"
  gunzip -f ./*.gz 2>/dev/null; ls | head -3 >/dev/null
  export SAS_ODF="$W/odf"; cd "$W" || exit 1
  cifbuild withccfpath=yes ccfpath="$XMM_CCF" fullpath=yes calindexset=ccf.cif analysisdate=now >cifbuild.log 2>&1 || { echo "cifbuild failed $o"; continue; }
  export SAS_CCF="$W/ccf.cif"
  odfingest odfdir="$W/odf" outdir="$W" >odfingest.log 2>&1 || { echo "odfingest failed $o"; continue; }
  export SAS_ODF=$(ls "$W"/*SUM.SAS | head -1)
  epchain >epchain.log 2>&1
  EVT=$(ls -S "$W"/*PN*PIEVLI*.FTZ "$W"/*PN*PIEVLI*.FIT 2>/dev/null | head -1); [ -z "$EVT" ] && { echo "no pn events $o"; continue; }
  atthkgen atthkset=atthk.fits timestep=1 >atthkgen.log 2>&1
  # flare screening
  evselect table="$EVT" withrateset=yes rateset=lc.fits maketimecolumn=yes timebinsize=100 makeratecolumn=yes \
     expression='#XMMEA_EP && (PI in [10000:12000]) && (PATTERN==0)' >lc.log 2>&1
  CUT=$(${PYX:-python3} - <<'PY'
import numpy as np
from astropy.io import fits
r = fits.getdata('lc.fits', 'RATE')['RATE']; r = r[np.isfinite(r)]
m = np.median(r); print(f"{m + 3*max(1.4826*np.median(abs(r-m)), np.sqrt(max(m,1e-3)/100.)):.4f}")
PY
)
  tabgtigen table=lc.fits expression="RATE<=$CUT" gtiset=gti.fits >gti.log 2>&1
  evselect table="$EVT" withfilteredset=yes filteredset=clean.evt destruct=yes keepfilteroutput=yes \
     expression='#XMMEA_EP && gti(gti.fits,TIME) && (FLAG==0) && (PATTERN<=4) && (PI in [200:12000])' >clean.log 2>&1
  evselect table=clean.evt imagebinning=binSize imageset=img.fits withimageset=yes xcolumn=X ycolumn=Y ximagebinsize=80 yimagebinsize=80 \
     expression='PI in [500:2000]' writedss=yes updateexposure=yes withxranges=no >img.log 2>&1
  eexpmap imageset=img.fits attitudeset=atthk.fits eventset=clean.evt expimageset=exp.fits withvignetting=yes \
     pimin=500 pimax=2000 attrebin=0.020626481 >eexp.log 2>&1
  emask expimageset=exp.fits detmaskset=mask.fits threshold1=0.3 threshold2=0.5 >emask.log 2>&1
  eboxdetect usemap=no imagesets=img.fits expimagesets=exp.fits detmasksets=mask.fits boxlistset=box.fits likemin=8 nruns=3 \
     pimin=500 pimax=2000 >ebox.log 2>&1
  # on-axis response (for exposure conversion to cm^2 s count/photon)
  evselect table=clean.evt spectrumset=spec.pi energycolumn=PI spectralbinsize=5 withspecranges=yes specchannelmin=0 specchannelmax=20479 \
     expression='(DETX,DETY) IN circle(0,0,300)' >spec.log 2>&1
  rmfgen spectrumset=spec.pi rmfset=rmf.fits >rmf.log 2>&1
  arfgen spectrumset=spec.pi arfset=onaxis.arf withrmfset=yes rmfset=rmf.fits badpixlocation=clean.evt extendedsource=no detmaptype=flat >arf.log 2>&1
  ${PYX:-python3} "$REPO/scripts/xray/xmm_finish.py" "$W" "$OUT" "$CUT" || { echo "finish failed $o"; continue; }
  cp onaxis.arf "$OUT/" 2>/dev/null
  touch "$OUT/DONE"; echo "done $o"
  rm -rf "$W"        # prune ODFs/events
done
