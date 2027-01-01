#!/usr/bin/env bash
# make_response.sh -- build the APEC emissivity grid used for S0 -> n_e0 (run in the CIAO conda env, needs Sherpa/XSPEC).
# No per-observation ARF/RMF is generated: the fluximage exposure map (cm^2 s count/photon) already contains the
# effective area, so only the absorbed photon flux per unit APEC norm is required (see emissivity.py docstring).
set -e
python -c "from sherpa.astro import xspec" 2>/dev/null || { echo "Sherpa/XSPEC not importable: activate the CIAO env"; exit 2; }
cd "$(dirname "$0")"
python emissivity.py --T 5 --z 0.3 --nh 0.03        # smoke print
python emissivity.py --grid cluster_list
