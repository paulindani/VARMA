"""Sequential synthetic orchestrator with the CLEAN RUNTIME protocol (one unit at a time).

Usage:  python synth_seq.py [dense sparse] [--outdir scratch/synth_cells]

Execution model, chosen so the recorded runtimes are clean (nothing else compute-heavy shares the
machine with the unit being timed):
  * cells, methods, and seeds run strictly ONE AT A TIME, in sequence;
  * within a seed, the eight sigma-grid CV fits run IN PARALLEL (grid_cv's process pool, one
    worker per sigma point) and the single refit at the PLL-selected sigma then runs ALONE;
  * before the seeds of each (d, method) block are timed, one untimed warm-up cycle compiles the
    executables (method and d are static jit arguments; seeds, T, and sigma are traced, so the
    warm-up covers every T of the block).

Per (regime, d, T, method, seed) one npz is written to --outdir with the schema synth_combine.py
consumes (perh, x, gnorm, sigma, ORDER, pilot, runtime [, tmean, rw for jmap]) plus the timing
fields `t_pilot`, `t_cv` (8-parallel CV wall), `t_refit` (solo refit wall); `runtime` is their
sum, the seed's clean wall-clock cost.  Cells are skipped if their npz exists (resumable).

The estimator and its selection are IDENTICAL to the paper protocol: dyadic sigma_off grid
2^1..2^-6 with diagonal groups pinned at SIGMA_DIAG, out-of-sample h=1 PLL on the last VAL_FRAC of
the training window, Hannan-Rissanen pilot start, 2000 L-BFGS iterations at maxcor=100 for CV fits
and refit alike.  The refit happens at the selected sigma only.
"""
import os, sys
for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ.setdefault(_v, os.environ.get('JOB_THREADS', '2'))
os.environ.setdefault('JAX_COMPILATION_CACHE_DIR',
                      os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.jax_cache'))
import time
import numpy as np, jax
jax.config.update('jax_enable_x64', True)
from varma import synth_dgp as O
from varma import core as V
from varma import hr_pilot as HP
from varma import grid_cv as GC

args = [a for a in sys.argv[1:]]
OUTDIR = os.path.join('scratch', 'synth_cells')
if '--outdir' in args:
    i = args.index('--outdir'); OUTDIR = args[i + 1]; args = args[:i] + args[i + 2:]
DGPS = args or ['dense', 'sparse']
os.makedirs(OUTDIR, exist_ok=True)

D_VALUES = [int(x) for x in os.environ.get('D_VALUES', '10,20,40').split(',')]
_T_DEFAULT = {10: [200, 400, 800], 20: [400, 800, 1600], 40: [800, 1600, 3200]}
T_BY_D = ({d: [int(x) for x in os.environ['T_VALUES'].split(',')] for d in (10, 20, 40)}
          if os.environ.get('T_VALUES') else _T_DEFAULT)
SEEDS = list(range(int(os.environ.get('NSEED', '8'))))
SIGMA_DIAG = float(os.environ.get('SIGMA_DIAG', '2.0'))
VAL_FRAC = float(os.environ.get('VAL_FRAC', '0.20'))
MAXITER = int(os.environ.get('MAXITER', '2000'))
MAXCOR = int(os.environ.get('MAXCOR', '100'))
ORDER = ['theta_diag', 'theta_off', 'phi_diag', 'phi_off']

P, Q, M, H = O.P, O.Q, O.M, O.H_MAX
V.set_spr_cap(V.SPR_CAP_DEFAULT)


def one_seed(DGP, d, T, meth, s):
    """One clean unit: pilot -> 8-parallel sigma CV -> solo refit.  Returns the result dict."""
    z, torg, Phi, Th, sd_, a = O.simulate(d, T, s, regime=DGP)
    orac = O.exact_oracle_fmse(a, Phi, Th, sd_, torg, per_horizon=True)
    WFIT = int(round((1.0 - VAL_FRAC) * T)); val_org = list(range(WFIT, T - H))

    t0 = time.time()
    x0 = HP.pilot_x0(np.asarray(z[:WFIT]), P, Q, 0, 0, 0, 0, None)
    t_pilot = time.time() - t0

    t0 = time.time()
    _, _, info = GC.grid_select(z, None, P, Q, 0, 0, 0, 0, M, T, WFIT, val_org, method=meth,
                                Psi_0=np.eye(d), nu_0=float(d + 4), sigma_diag=SIGMA_DIAG,
                                maxiter=MAXITER, maxcor=MAXCOR, refit=False, x0=x0)
    t_cv = time.time() - t0
    sig = {k: float(v) for k, v in info['sigma'].items()}

    t0 = time.time()
    A, _, finfo = V.seasonal_varmax_map(z, None, P, Q, 0, 0, 0, 0, M, T, H, sigma=sig, method=meth,
                                        Psi_0=np.eye(d), nu_0=float(d + 4),
                                        maxiter=MAXITER, maxcor=MAXCOR, x0=x0)
    t_refit = time.time() - t0

    res = dict(perh=O._fmse(z, np.asarray(A), torg, per_horizon=True) / orac,
               x=np.asarray(finfo['x']), gnorm=float(finfo['gnorm']),
               theta_norm=float(finfo['theta_norm']), kb_radius=float(finfo['kb_radius']),
               spr_cap=float(finfo['spr_cap']), val_nll=float(info['val_pll']),
               sigma=np.array([sig[k] for k in ORDER]), ORDER=np.array(ORDER, dtype=object),
               sigma_off_pll=float(sig['phi_off']), pilot=int(x0 is not None),
               t_pilot=t_pilot, t_cv=t_cv, t_refit=t_refit,
               runtime=float(t_pilot + t_cv + t_refit),
               oracle_perh=orac, d=d, T=T, seed=s, dgp=DGP, meth=meth)
    if meth == 'jmap':                  # naive baselines are sigma-free; carried so combine needs no JAX
        org = np.asarray(torg); c = z[:T].mean(0)
        res['tmean'] = np.array([np.mean((c[None] - z[org + h]) ** 2) for h in range(1, H + 1)]) / orac
        res['rw'] = np.array([np.mean((z[org] - z[org + h]) ** 2) for h in range(1, H + 1)]) / orac
    return res


if __name__ == '__main__':
    t_all = time.time()
    for d in D_VALUES:                                       # methods inside d: one warm-up serves all T
        for meth in ('rls', 'jmap'):
            todo = [(DGP, T, s) for DGP in DGPS for T in T_BY_D[d] for s in SEEDS
                    if not os.path.exists(os.path.join(OUTDIR, f'{DGP}_d{d}_T{T}_s{s}_{meth}.npz'))]
            if not todo:
                print(f"[skip] d={d} {meth}: all cells present", flush=True); continue
            tw = time.time()                                  # warm-up: compile the (d, method) executables
            one_seed(todo[0][0], d, todo[0][1], meth, todo[0][2])
            print(f"[warm] d={d} {meth} executables compiled ({time.time()-tw:.0f}s)", flush=True)
            for DGP, T, s in todo:                            # the timed units, strictly one at a time
                res = one_seed(DGP, d, T, meth, s)
                out = os.path.join(OUTDIR, f'{DGP}_d{d}_T{T}_s{s}_{meth}.npz')
                tmp = out.replace('.npz', f'.tmp{os.getpid()}.npz')
                np.savez(tmp, **res); os.replace(tmp, out)
                print(f"[done] {os.path.basename(out)}  so={res['sigma_off_pll']:g} "
                      f"h1={float(res['perh'][0]):.4f}  cv={res['t_cv']:.2f}s refit={res['t_refit']:.2f}s "
                      f"total={res['runtime']:.2f}s", flush=True)

    print("\n==== per-cell runtime summary (mean +- sd over seeds; seconds) ====", flush=True)
    for DGP in DGPS:
        for d in D_VALUES:
            for T in T_BY_D[d]:
                row = []
                for meth in ('rls', 'jmap'):
                    rt = [float(np.load(os.path.join(OUTDIR, f'{DGP}_d{d}_T{T}_s{s}_{meth}.npz'),
                                        allow_pickle=True)['runtime']) for s in SEEDS
                          if os.path.exists(os.path.join(OUTDIR, f'{DGP}_d{d}_T{T}_s{s}_{meth}.npz'))]
                    row.append(f"{meth} {np.mean(rt):6.2f}+-{np.std(rt):5.2f}" if rt else f"{meth} --")
                print(f"  {DGP:6s} d={d:2d} T={T:4d}:  " + "   ".join(row), flush=True)
    print(f"==== synth_seq done ({time.time()-t_all:.0f}s) ====", flush=True)
