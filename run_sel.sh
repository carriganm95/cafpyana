#!/bin/bash
# Run the event selection over every .df under INPUT_DIR, 10 files per batch, NPAR at a time.
# usage: run_sel.sh SAMPLE SELECTION INPUT_DIR WORK_DIR NPAR [TAGS]
#   SELECTION: signal | pi0_sideband | both  (both: sideband pickles go to WORK_DIR/batches_pi0_sideband)
#   TAGS: comma-separated universe tags (MC only), e.g. Flux,GENIE,...
S=$1; SEL=$2; IN=$3; WD=$4; NP=$5; TAGS=$6
cd "$(dirname "$(readlink -f "$0")")"
export NUENP0PI_PLOT_VARS=${PLOT_VARS:-E_nu,electron-e,proton-p,num-protons,tki-del_Tp,tki-del_alpha,tki-del_phi,opening_angle,opening_angle_beam,pi0-mass,leading-photon-e,subleading-photon-e}
mkdir -p $WD/lists $WD/batches $WD/logs
find $IN -name '*.df' | sort > $WD/all.list
rm -f $WD/lists/files_*; split -l 10 -d -a 3 $WD/all.list $WD/lists/files_
echo "$S / $SEL: $(wc -l < $WD/all.list) files, $(ls $WD/lists/files_* | wc -l) batches"
EXTRA=""; [ -n "$TAGS" ] && EXTRA="-mc_univ_syst $TAGS"
i=0
for L in $WD/lists/files_*; do
  while (( $(jobs -rp | wc -l) >= NP )); do sleep 5; done
  nice python run_event_selection_map.py -sample $S -selection $SEL -job_id $i -out_dir $WD/batches \
      -filelist $L -skip_existing $EXTRA > $WD/logs/sel_$i.log 2>&1 &
  i=$((i+1))
done
wait
echo ALL DONE
