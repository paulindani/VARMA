#!/usr/bin/env bash
# ================================================================================================
#  Install what the campaign needs.  Works against whatever python is active:
#
#      ./install_deps.sh                  install into the current python / $VENV
#      MAKE_VENV=1 ./install_deps.sh      create <repo>/.venv first (config.sh then finds it)
#      SKIP_R=1 ./install_deps.sh         python only; the bigtime baseline will be skipped
#
#  R is optional and is only used for the `bigtime` baseline (sparseVAR / sparseVARMA).  Everything
#  else -- RLS, JMAP and the remaining baselines -- is pure python.  Installing R needs a
#  package manager and usually root, so this script installs it only when it can: on Debian/Ubuntu
#  as root via apt, or via an already-present R.  Otherwise it prints what to install and carries
#  on, and the drivers detect the missing Rscript and skip that baseline rather than failing.
# ================================================================================================
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"

if [ "${MAKE_VENV:-0}" = 1 ] && [ ! -d "$REPO/.venv" ]; then
  echo "=== creating $REPO/.venv ==="
  "${PYTHON:-python3}" -m venv "$REPO/.venv"
  # shellcheck disable=SC1091
  source "$REPO/.venv/bin/activate"
fi
source "$HERE/config.sh"

echo "=== python deps ($PY) ==="
# jax is pinned: the campaign was run on 0.10.0 and later versions have changed L-BFGS internals.
"$PY" -m pip install --upgrade pip >/dev/null 2>&1
"$PY" -m pip install "numpy" "scipy" "jax[cpu]==0.10.0" "optax" "pandas" "statsmodels" "matplotlib" \
  2>&1 | tail -20
"$PY" -m pip install -e "$REPO" >/dev/null && echo "editable-installed varma package" \
  || echo "editable install failed; config.sh exports PYTHONPATH so the campaign still runs"

if [ "${SKIP_R:-0}" != 1 ]; then
  if ! command -v R >/dev/null 2>&1; then
    if [ "$(id -u)" = 0 ] && command -v apt-get >/dev/null 2>&1; then
      echo "=== installing R (apt) ==="
      export DEBIAN_FRONTEND=noninteractive
      apt-get update -qq
      apt-get install -y -qq --no-install-recommends r-base-dev build-essential gfortran 2>&1 | tail -5
    else
      echo "=== R not found and cannot install it here ==="
      echo "    install R yourself (e.g. 'brew install r', 'conda install -c conda-forge r-base',"
      echo "    or your distro's r-base-dev), then re-run with the bigtime step below."
    fi
  fi
  if command -v R >/dev/null 2>&1; then
    echo "=== bigtime ==="
    R -e 'if (!requireNamespace("bigtime", quietly=TRUE))
            install.packages("bigtime", repos="https://cloud.r-project.org")' 2>&1 | tail -25
  fi
fi

echo "=== VERIFY ==="
"$PY" -c "import numpy,scipy,jax,optax;print('numpy',numpy.__version__);print('scipy',scipy.__version__);print('jax',jax.__version__);print('optax',optax.__version__);print('devices',jax.devices())"
if command -v R >/dev/null 2>&1; then
  R -e 'library(bigtime); packageVersion("bigtime")' 2>&1 | tail -4
else
  echo "R absent -- bigtime baseline will be skipped by the drivers"
fi
echo "=== configuration the drivers will use ==="
config_banner
