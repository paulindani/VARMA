#!/usr/bin/env bash
# ================================================================================================
#  Shared configuration for every campaign script in this directory.  SOURCE it, do not run it:
#      source "$(dirname "$0")/config.sh"
#
#  Everything is derived from where this file sits, so the campaign runs from any checkout on any
#  machine: no absolute paths, and results are written next to the code.
#
#  Override any of these from the environment:
#    REPO        repo root (parent of this directory)      auto: from this file's location
#    RESULTS     final npz + runtimes.json                 default $REPO/results
#    LOGS        per-phase stdout/stderr                   default $REPO/logs
#    SCRATCH     regenerable intermediates                 default $REPO/scratch
#    PY          python interpreter                        default $VENV/bin/python, else python3
#    VENV        virtualenv to activate                    auto: $REPO/.venv or $REPO/venv if present
#    NCORES      informational core count for the banner   auto: nproc / hw.ncpu
# ================================================================================================

EXPDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="${REPO:-$(cd "$EXPDIR/.." && pwd)}"
cd "$REPO" || exit 1

RESULTS="${RESULTS:-$REPO/results}"
LOGS="${LOGS:-$REPO/logs}"
SCRATCH="${SCRATCH:-$REPO/scratch}"
mkdir -p "$RESULTS" "$LOGS" "$SCRATCH"
export REPO RESULTS LOGS SCRATCH EXPDIR
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"   # makes `import varma` work without an install

# ---- interpreter ---------------------------------------------------------------------------------
# Activate a virtualenv only if one is pointed at or sitting in the repo; otherwise use whatever
# python3 is on PATH, so a conda env / system python / module-loaded python all work unchanged.
if [ -z "${VENV:-}" ]; then
  for _c in "$REPO/.venv" "$REPO/venv"; do [ -f "$_c/bin/activate" ] && VENV="$_c" && break; done
fi
if [ -n "${VENV:-}" ] && [ -f "$VENV/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
fi
PY="${PY:-$(command -v python3 || command -v python)}"
export PY
export RSCRIPT="${RSCRIPT:-$(command -v Rscript)}"      # empty if R is absent; bigtime phases skip

# JAX compiles a lot of nearly-identical executables; a persistent cache turns repeat launches
# from minutes of compilation into seconds.
export JAX_COMPILATION_CACHE_DIR="${JAX_COMPILATION_CACHE_DIR:-$REPO/.jax_cache}"
ulimit -n 65535 2>/dev/null || true

NCORES="${NCORES:-$(nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)}"
export NCORES

# ---- runtime bookkeeping --------------------------------------------------------------------------
# Each phase's wall time lands in $RESULTS/runtimes.json; every individual unit also stores its own
# t_cv / t_refit / runtime inside its npz.  The paper's runtime appendix is built from these.
stamp() {   # stamp <key> <seconds> <status>
  local lock="$RESULTS/.runtimes.lock" i=0
  while ! mkdir "$lock" 2>/dev/null; do
    i=$((i + 1)); [ "$i" -gt 100 ] && { rm -rf "$lock"; break; }   # stale lock from a killed phase
    sleep 0.1 2>/dev/null || sleep 1
  done
  "$PY" - "$1" "$2" "$3" "$RESULTS/runtimes.json" <<'PY'
import json, os, sys, time
key, secs, status, f = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]
d = json.load(open(f)) if os.path.exists(f) else {}
d[key] = {'seconds': secs, 'hours': round(secs / 3600, 3), 'status': status,
          'finished_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
json.dump(d, open(f, 'w'), indent=2, sort_keys=True)
PY
  rmdir "$lock" 2>/dev/null
}
run_phase() {   # run_phase <key> <logfile> <command...>
  local key=$1 log=$2; shift 2
  echo "[$(date +%T)] START $key -> $log"
  local t0 t1 rc
  t0=$(date +%s)
  ( "$@" ) > "$log" 2>&1; rc=$?
  t1=$(date +%s)
  stamp "$key" $((t1 - t0)) "$([ $rc -eq 0 ] && echo ok || echo "rc=$rc")"
  echo "[$(date +%T)] END   $key  $((t1 - t0))s  rc=$rc"
  return $rc
}

config_banner() {
  echo "repo=$REPO"
  echo "python=$PY ($("$PY" -V 2>&1))${VENV:+  venv=$VENV}"
  echo "Rscript=${RSCRIPT:-<not found: bigtime phases will be skipped>}"
  echo "cores=$NCORES"
  echo "results=$RESULTS  logs=$LOGS  scratch=$SCRATCH"
}
