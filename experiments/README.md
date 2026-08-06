# experiments — campaign drivers

Scripts that reproduce every experiment in the paper: synthetic (dense + sparse), Dominick's,
Beijing and Singapore, with all baselines. Everything runs on one multicore machine and writes
next to the code: `config.sh` derives the repo root from its own location and every driver
sources it.

```bash
experiments/install_deps.sh          # python deps (+ R/bigtime where it can)
experiments/run_all.sh               # the whole campaign
```

## Execution model

The campaign is organized so every recorded runtime is clean — nothing else compute-heavy shares
the machine with the unit being timed:

- **Strictly sequential across units.** The four experiments run one after another; within the
  synthetic experiment, cells, methods, and seeds run one at a time; within a real-data
  experiment, the estimators/models run one at a time.
- **Parallel inside each unit.** The eight-point ridge sigma grid runs one process per point
  (`GRID_WORKERS`); baseline CV candidate grids (VAR/BVAR order-and-prior grids, componentwise
  orders, the per-product ARMAX grids) run one process per candidate (`CV_WORKERS`); once a
  configuration is frozen, the rolling-window refits run one process per window
  (`WINDOW_WORKERS`), and bigtime's per-window R fits likewise, each with its own scratch dir.

Every unit records `t_cv` (parallel-CV wall), `t_refit` (refit wall), and `runtime` in its npz;
per-phase wall times are appended to `$RESULTS/runtimes.json`.

## Files

| file | role |
|---|---|
| `config.sh`         | shared setup: paths, interpreter, runtime stamping. Sourced by every driver, never run on its own |
| `install_deps.sh`   | python deps; R + **bigtime** when a package manager is available |
| `run_all.sh`        | **the whole campaign**: synthetic, Dominick's, Beijing, Singapore, one after another |
| `run_synth_jobs.sh` | the synthetic experiment on its own (see `synth_seq.py`) |
| `seasonal_combine.py` | merges a seasonal experiment's per-model checkpoints into its final npz + DM table |

## Paths and knobs

| variable | default | meaning |
|---|---|---|
| `RESULTS` | `<repo>/results` | final npz + `runtimes.json` |
| `LOGS`    | `<repo>/logs`    | per-phase stdout/stderr |
| `SCRATCH` | `<repo>/scratch` | per-seed cells, bigtime scratch |
| `PY` / `VENV` | auto-detected | interpreter / virtualenv to activate |
| `PHASES`  | `synth dominicks beijing singapore` | which experiments to run |
| `GRID_WORKERS` | 8 | processes for the sigma-grid CV |
| `CV_WORKERS` | cores − 2 | processes for baseline CV candidate grids |
| `WINDOW_WORKERS` | min(windows, 8) | processes for the rolling-window refits |

Everything is **resumable**: a unit whose output npz or checkpoint exists is skipped, so a
re-launch continues rather than restarts. `DRY_RUN=1 run_all.sh` prints the plan and runs nothing;
`SMOKE=1` on the seasonal drivers runs a tiny end-to-end check (one window, m=64, reduced grids).

## Portability

**R is optional.** It is used only for the `bigtime` baseline. Without `Rscript` on `PATH` the
drivers say so and skip that baseline; every other model is pure python.

**One known R cleanup gotcha**: if a run is killed mid-bigtime, orphaned R workers can linger;
they match `pkill -f exec/R` (the running binary is `<R_HOME>/bin/exec/R`, so a pattern on
`Rscript` misses them).
