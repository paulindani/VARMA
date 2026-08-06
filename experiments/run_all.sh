#!/usr/bin/env bash
# ================================================================================================
#  MASTER CAMPAIGN DRIVER -- every experiment in the paper, under the CLEAN RUNTIME protocol.
#
#  Units are timed with nothing else compute-heavy on the machine, so the recorded runtimes are
#  clean.  Concretely, everything at the top level is STRICTLY SEQUENTIAL:
#    * the four experiments run one after another (synth -> Dominick's -> Beijing -> Singapore);
#    * within the synthetic experiment, cells, methods and seeds run one at a time;
#    * within a real-data experiment, the estimators/models run one at a time.
#  The parallelism lives INSIDE each timed unit:
#    * the eight-point ridge sigma grid runs one process per point (GRID_WORKERS);
#    * baseline CV candidate grids run one process per candidate (CV_WORKERS);
#    * once a configuration is frozen, the rolling-window refits run one process per window
#      (WINDOW_WORKERS), and bigtime's per-window R fits likewise.
#
#      ./run_all.sh                                  full campaign
#      PHASES="synth dominicks" ./run_all.sh         a subset
#      DRY_RUN=1 ./run_all.sh                        print the plan and exit, run nothing
#
#  Everything is resumable: finished cells/checkpoints are skipped on re-launch.  Per-phase wall
#  times land in $RESULTS/runtimes.json; per-unit CV/refit times land inside each npz (t_cv,
#  t_refit, runtime).
# ================================================================================================
set -uo pipefail
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/config.sh"

# ${PHASES-...} not ${PHASES:-...}: an explicitly EMPTY PHASES must mean "nothing", not everything.
PHASES=${PHASES-"synth dominicks beijing singapore"}

echo "================ MASTER CAMPAIGN $(date) ================"
config_banner
echo "phases (strictly sequential): $PHASES"
if [ "${DRY_RUN:-0}" != 0 ]; then echo "DRY_RUN: nothing launched."; exit 0; fi
T_ALL0=$(date +%s)

# ---------------------------------------------------------------- synthetic
if [[ " $PHASES " == *" synth "* ]]; then
  run_phase synth_seq "$LOGS/synth_seq.log" \
    "$PY" experiments/synth_seq.py dense sparse --outdir "$SCRATCH/synth_cells"
  if [ -n "${RSCRIPT:-}" ]; then                     # sparse-VARMA baseline (R); runs after, alone
    run_phase synth_bigtime_dense "$LOGS/synth_bigtime_dense.log" \
      env STAGE=bigtime REGIME=dense OUT="$RESULTS/synth_dense.npz" "$PY" experiments/synth_orch_pll.py || true
    run_phase synth_bigtime_sparse "$LOGS/synth_bigtime_sparse.log" \
      env STAGE=bigtime REGIME=sparse OUT="$RESULTS/synth_sparse.npz" "$PY" experiments/synth_orch_pll.py || true
  else
    echo "  [synth] Rscript absent -- bigtime baseline skipped"
  fi
  run_phase synth_combine "$LOGS/synth_combine.log" \
    "$PY" experiments/synth_combine.py dense sparse --outdir "$SCRATCH/synth_cells" --resultsdir "$RESULTS"
  run_phase synth_dm "$LOGS/synth_dm.log" \
    "$PY" experiments/synth_dm_all.py dense sparse --dir "$RESULTS"
fi

# ---------------------------------------------------------------- Dominick's
if [[ " $PHASES " == *" dominicks "* ]]; then
  run_phase dominicks "$LOGS/dominicks.log" env \
    M=20 VAL_FRAC=0.20 RESUME=1 \
    ESTIMATORS=tmean,stay,comp_armax,varx,bvarx,varmax_rls,varmax_jmap,varma_rls,varma_jmap,bigtime \
    PANEL=Data/dominicks/dominicks_varmax_basket12.npz OUT="$RESULTS/dominicks_varmax_units.npz" \
    "$PY" experiments/orchestrate_dominicks_varmax.py
fi

# ---------------------------------------------------------------- hourly panels
if [[ " $PHASES " == *" beijing "* ]]; then
  run_phase beijing "$LOGS/beijing.log" env \
    STAGE=cvtest RESUME=1 OUT="$RESULTS/beijing_o3.npz" BT_DIR="$SCRATCH/bt_beijing" \
    "$PY" experiments/seasonal_beijing.py
  run_phase beijing_combine "$LOGS/beijing_combine.log" \
    "$PY" experiments/seasonal_combine.py "$RESULTS/beijing_o3.npz"
fi
if [[ " $PHASES " == *" singapore "* ]]; then
  run_phase singapore "$LOGS/singapore.log" env \
    STAGE=cvtest RESUME=1 OUT="$RESULTS/sg_weather.npz" BT_DIR="$SCRATCH/bt_singapore" \
    "$PY" experiments/seasonal_singapore.py
  run_phase singapore_combine "$LOGS/singapore_combine.log" \
    "$PY" experiments/seasonal_combine.py "$RESULTS/sg_weather.npz"
fi

stamp CAMPAIGN_TOTAL $(( $(date +%s) - T_ALL0 )) done
echo "================ MASTER CAMPAIGN DONE $(date) ================"
cat "$RESULTS/runtimes.json"
