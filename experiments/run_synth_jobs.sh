#!/usr/bin/env bash
# Synthetic campaign on its own (run_all.sh runs this same sequence as its synth phase).
# Clean-runtime protocol: cells, methods and seeds strictly sequential; within a seed the 8-point
# sigma CV runs one process per point and the refit at the selected sigma runs alone.  See
# synth_seq.py for the protocol and the timing fields.
#     ./run_synth_jobs.sh
#     T_VALUES=200 NSEED=2 D_VALUES=10 ./run_synth_jobs.sh     # a subset
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/config.sh"
echo "==== synth (sequential clean-runtime protocol)  $(date) ===="
config_banner
run_phase synth_seq "$LOGS/synth_seq.log" \
  "$PY" experiments/synth_seq.py dense sparse --outdir "$SCRATCH/synth_cells"
run_phase synth_combine "$LOGS/synth_combine.log" \
  "$PY" experiments/synth_combine.py dense sparse --outdir "$SCRATCH/synth_cells" --resultsdir "$RESULTS"
run_phase synth_dm "$LOGS/synth_dm.log" \
  "$PY" experiments/synth_dm_all.py dense sparse --dir "$RESULTS"
echo "==== synth done $(date) ===="
