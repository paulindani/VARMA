# Scalable estimation of VARMA models — code

Reference implementation and experiment drivers for the paper *Scalable estimation of VARMA
models* (Paulin and Elvira). The library fits dense truncated VARMA(p,q,m) models by two
estimators: **RLS** (regularized least squares, isotropic noise) and **JMAP** (MAP under a
Sigma-marginalized likelihood with an inverse-Wishart prior). Both operate in the unconstrained
partial-autocorrelation (PAR) coordinates, so stationarity and invertibility hold by construction,
see the data only through fixed-size Parseval sufficient statistics (per-iteration cost independent
of the series length T), and evaluate the truncated AR(infinity) coefficients by FFT (near-linear
in the truncation m). Multiplicative seasonal factors, exogenous regressors (VARMAX), and
incremental rolling refits are supported through the same API.

The library is an installable package (`varma/`, see `pyproject.toml`; `pip install -e .`), and
the experiment drivers in `experiments/` are thin wrappers over it. The campaign scripts export
`PYTHONPATH` so the drivers also run without any install.

## Requirements

- Python >= 3.11 (the paper's runs used 3.14) with `numpy`, `scipy`, `jax==0.10.0` (CPU, pinned:
  later versions changed L-BFGS-relevant internals), `optax`, `pandas`, `statsmodels`,
  `matplotlib`.
- Optional: R (>= 4.2) with the `bigtime` package for the sparse-VAR/VARMA baseline and the `MTS`
  package for the classical conditional-MLE comparison. Every other model is pure Python; the
  drivers detect a missing `Rscript` and skip those baselines.

```bash
experiments/install_deps.sh              # installs python deps into the active python (+ R/bigtime where it can)
MAKE_VENV=1 experiments/install_deps.sh  # same, but creates <repo>/.venv first
```

## Layout

### Core library

| file | role |
|---|---|
| `varma/core.py` | The estimation library. PAR map (`_par_map`, innovation-anchored, full stable set), Parseval sufficient statistics, RLS/JMAP losses, and the general single-window fit `seasonal_varmax_map(Z, X, p, q, P, Q, s, sx, m, window, h_max, sigma=..., method='rls'|'jmap')` covering plain VARMA (`P=Q=0, X=None`), VARMAX (`X` given), and multiplicative seasonal models. Also: fixed spectral cap (`SPR_CAP_DEFAULT=0.995`, `set_spr_cap`), the K_B squashing `sigma_B` (`KB_RADIUS=100` default, `set_kb_radius`, exact inverse `kb_unsquash`), forecast-coefficient extraction, and rolling/online statistic updates. |
| `varma/lbfgs_mt.py` | Standalone L-BFGS with More-Thuente line search in JAX (used by every fit). |
| `varma/grid_cv.py` | Dyadic ridge-sigma grid selection (`grid_select`): 8 independent fits per candidate order, one process per grid point, scored by out-of-sample h=1 predictive log-likelihood (PLL). |
| `varma/hr_pilot.py` | Hannan-Rissanen pilot initializer; returns the optimizer's unconstrained coordinates (the sigma_B preimage of the pilot's PAR point). |
| `varma/pll_cv.py` | The PLL criterion utilities shared by all model classes. |
| `varma/dm_report.py`, `varma/forecast_tests.py` | Diebold-Mariano tables (Newey-West variance, Harvey small-sample correction) written as `.tex` next to each result file. |
| `varma/baselines/` | VAR / Bayesian VAR / VARX / BVARX baselines (`var.py`, `bayes.py`, `varx.py`). |

### Experiment drivers

| file | experiment |
|---|---|
| `varma/synth_dgp.py` | Synthetic VARMA(2,2) data generator (PAR-space sampling, ill-conditioned innovation covariance) and the exact oracle forecast MSE. |
| `experiments/synth_seq.py` | The synthetic driver: cells, methods, and seeds strictly one at a time; per seed, the 8-point sigma CV runs one process per point and the refit at the PLL-selected sigma runs alone; writes one per-seed npz with `t_cv`/`t_refit`/`runtime`. |
| `experiments/synth_combine.py`, `experiments/synth_dm_all.py` | Assembly into `results/synth_{dense,sparse}.npz`; per-cell DM tests against JMAP. |
| `experiments/plot_synth_oracle.py` | Regenerates the oracle-relative figures (`fig_synth_oracle_*.pdf`) from the assembled npz. |
| `experiments/synth_orch_pll.py`, `experiments/synth_bigtime_pll.py/.R` | The `bigtime` sparse-VARMA column of the synthetic tables (R, lambda-path scored by PLL). |
| `experiments/mts_baseline.py`, `experiments/mts_varma.R` | Classical Gaussian conditional-MLE VARMA via R's `MTS` on the identical synthetic series (the non-invertibility comparison in the paper); asserts bit-identical data against the campaign's stored oracle before comparing. |
| `experiments/orchestrate_dominicks_varmax.py` | Dominick's retail panel: units ~ price VARMAX/VARMA (RLS/JMAP) against componentwise ARMAX, VARX, BVARX, naive baselines; W0-frozen protocol. `experiments/dominicks_bigtime_varx.py/.R` adds the sparse VARX row. |
| `experiments/seasonal_rolling.py` | General seasonal rolling driver (CV on the first window, frozen; per-window refits; per-model checkpoints; resumable). |
| `experiments/seasonal_beijing.py`, `experiments/seasonal_singapore.py` | The two hourly panels (Beijing O3 d=12, Singapore weather d=11), diurnal period s=24, m=1024. `experiments/beijing_prep.py`, `experiments/beijing_deseason.py` hold the causal preprocessing; `experiments/bigtime_units_pll.py`, `experiments/beijing_o3_bigtime.R` the sparse baseline. |

### Campaign scripts (`experiments/`)

`config.sh` (shared paths and interpreter), `run_all.sh` (the whole campaign, strictly
sequential across experiments and units), `run_synth_jobs.sh` (the synthetic experiment on its
own), `seasonal_combine.py` (merges a seasonal experiment's per-model checkpoints),
`install_deps.sh`. See [experiments/README.md](experiments/README.md) for the execution model and
the worker knobs.

### Data (`Data/`)

- `beijing_air_pollutants_2013_2019.csv`, `beijing_air_multistation.csv`: hourly Beijing air
  quality, 12 stations.
- `singapore_weather_hourly_2000_2025.csv`: hourly Singapore weather station panel.
- `dominicks/`: `build_panel.py`, which derives the baskets from the shipped 28-category weekly
  panel (`dominicks_weekly_panel.npz`; no download). With `FROM_RAW=1` it instead fetches the raw
  Dominick's category archives (`w*.zip`, ~0.9 GB, auto-downloaded from the Kilts Center) and rebuilds
  the full 28-category weekly panel and derives the paper's 12-category basket
  (`dominicks_varmax_basket12.npz`: every food and drink category with under 10% of weeks
  missing; every excluded food or drink category is missing at least 23.6%. The rule is stated
  in the script).

Dataset descriptions and sources are given in the experiments section of the paper.

### Results (`results/`)

The campaign outputs ship with the code, so every table can be re-derived without refitting:
final npz per experiment, per-model `*_ckpt.npz` checkpoints (each with per-origin losses `oloss`
for the DM tests and its fit `runtime`), DM `.tex` tables, and `runtimes.json` (wall-clock stamps;
the `_derived_from_job_records` block is the authoritative aggregate).

## Reproducing the paper

Everything is resumable (a job whose output exists is skipped) and writes under `results/`,
`scratch/`, and `logs/` next to the code. The whole suite runs in a few hours on a high
core-count CPU such as an AMD EPYC; `run_all.sh` sizes itself to whatever machine it finds
(`NCORES` to override).

```bash
DRY_RUN=1 experiments/run_all.sh     # print the plan, run nothing
experiments/run_all.sh               # the whole campaign
PHASES="synth dominicks" experiments/run_all.sh   # a subset
```

Per experiment:

**Synthetic accuracy tables, oracle figure, per-fit runtime table.**
```bash
experiments/run_synth_jobs.sh
```
288 units (2 regimes x 9 (d,T) cells x 8 seeds x 2 methods) run strictly one at a time; within
each, the 8-point sigma CV runs in parallel and the selected-sigma refit runs alone, so every
unit's recorded runtime is clean.  Then assembly and DM tests; outputs
`results/synth_{dense,sparse}.npz` (+`_sigma`, `_params`). The
`bigtime` column comes from `STAGE=bigtime python experiments/synth_orch_pll.py`; the figures from
`python experiments/plot_synth_oracle.py` (written one directory above the code root, which is where the
paper's `.tex` includes them from).

**Classical-MLE comparison (MTS).**
```bash
python experiments/mts_baseline.py               # d=10, T=800, 8 seeds, both regimes; needs R + MTS
```
Fits the sixteen series of the paper in parallel and writes
`results/mts_synth_d10_T800.npz` with fitted operators, spectral radii, and oracle-relative
errors.

**Dominick's retail panel.**
```bash
M=20 VAL_FRAC=0.20 RESUME=1 \
ESTIMATORS=tmean,stay,comp_armax,varx,bvarx,varmax_rls,varmax_jmap,varma_rls,varma_jmap,bigtime \
PANEL=Data/dominicks/dominicks_varmax_basket12.npz OUT=results/dominicks_varmax_units.npz \
python experiments/orchestrate_dominicks_varmax.py
```
All ten estimators of the retail table; the DM table is written
alongside as `dominicks_varmax_units_dm.tex`. `run_all.sh` runs this same command.

**Beijing and Singapore hourly panels.**
```bash
STAGE=cvtest python experiments/seasonal_beijing.py      # OUT=results/beijing_o3.npz in the campaign
STAGE=cvtest python experiments/seasonal_singapore.py    # OUT=results/sg_weather.npz
python experiments/seasonal_combine.py results/beijing_o3.npz
```
Models run one at a time; within a model, the sigma-grid CV runs one process per point, the
window refits one process per window (`WINDOW_WORKERS`), the baseline CV grids one process per
candidate (`CV_WORKERS`), and bigtime's per-window R fits likewise. A quick end-to-end check of
either driver runs with `SMOKE=1` (one window, m=64, reduced grids):
```bash
SMOKE=1 STAGE=cvtest MODELS=sarma_jmap,tmean,stay OUT=/tmp/bj.npz python experiments/seasonal_beijing.py
```

## Implementation notes tied to the paper

- **Protocol.** Every fit (CV and refit alike) runs L-BFGS for 2000 iterations at limited-memory
  depth 100, initialized from a Hannan-Rissanen pilot on the training observations; ridge sigma is
  selected on the dyadic grid `2^1..2^-6` by out-of-sample h=1 PLL (the only CV criterion); JMAP
  uses the IW(I_d, d+4) innovation prior.
- **Feasible set.** The PAR map already enforces stationarity and invertibility. On top of it the
  code applies a fixed spectral cap `c=0.995` (env `SPR_CAP`) and the smooth K_B squashing
  `sigma_B` with radius `B=100` (env `KB_RADIUS`; `0` disables), making the fitted PAR parameter
  ball-valued as in the paper's theory section. On the synthetic and retail fits both are inert
  (norms below 23, cap slack); on the near-unit-root hourly panels the seasonal factor pushes to
  the cap and some JMAP fits approach the K_B boundary, where the two devices supply the
  persistence bound the theory assigns them. Each checkpoint records `theta_norm`, `kb_radius`,
  and `spr_cap` so this can be checked per fit.
- **Optimizer coordinates.** The state passed to and returned from `seasonal_varmax_map` (`x0`,
  `info['x']`) lives in the unconstrained squashed coordinates; warm-start from a previous
  `info['x']` directly, and map a PAR-space initializer through `varmax.kb_unsquash` first
  (`hr_pilot.pilot_x0` already does).
- **Reproduction tolerance.** Rerunning reproduces the paper's tables to display precision (4
  decimals), not bit-for-bit: floating-point summation order differs across machines and process
  counts, and L-BFGS stops at tolerance-level-different points. Cross-validation selections
  (orders and sigma) are expected to match exactly; they did in our re-runs.

## Practical notes

- R is optional; without `Rscript` the `bigtime` baselines are skipped and everything else runs.
- Every driver is resumable: finished cells and checkpoints are skipped on re-launch, so an
  interrupted campaign continues where it stopped.
- `python -m pyflakes varma/*.py varma/baselines/*.py experiments/*.py` and `bash -n experiments/*.sh` are the quick static
  checks; a full tiny-budget smoke of every driver is possible via the env knobs above
  (`MAXITER`, `SIGMA_GRID`, `SMOKE=1`, `ESTIMATORS`, `MODELS`).
