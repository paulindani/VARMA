"""Synthetic VARMA(2,2) orchestrator -- VARMA (RLS / JMAP) + sparse VARMA (bigtime), over a d x T
grid, all on the single general API in varmax.py (grid_cv.grid_select with
P=Q=0, d_x=0).  No model code here -- only simulate, parallelize, evaluate.

Engine (chosen 2026-06-25): the per-group ridge sigma is selected by out-of-sample h=1 PLL via scipy
a dyadic grid driving the stable-jit _sx_map_core (grid_cv.py); seeds are parallelized with
mp.Pool (the deep-nested all-JAX NM was impractical at d=40).

STAGES (separate processes, so shard_map and mp.Pool never coexist -> no all-gather deadlock):
  STAGE=jmap     mp.Pool over (d,T,seed): RLS/JMAP grid-CV + naive tmean/rw -> OUT + <OUT>_sigma.npz
  STAGE=bigtime  mp.Pool over (d,T,seed): sparse VARMA (R)                 -> merge into OUT
  STAGE=all      dev convenience (one process): jmap mp.Pool + naive (no bigtime)
Reports oracle-relative per-h MSE, mean +/- SE over seeds per (d, T)."""
import os, time
for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '16')   # OpenBLAS builds cap at 64/128 threads; uncapped -> segfault on many-core hosts
STAGE = os.environ.get('STAGE', 'all')
# jmap / bigtime / all run an mp.Pool of workers -> cap per-worker threads
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
if '--xla_cpu_multi_thread_eigen' not in os.environ.get('XLA_FLAGS', ''):
    os.environ['XLA_FLAGS'] = (os.environ.get('XLA_FLAGS', '') + ' --xla_cpu_multi_thread_eigen=false').strip()
# Persistent on-disk XLA compile cache: each (d, method) executable is compiled ONCE (in the parent
# pre-warm below) and then LOADED by every spawn worker, instead of all workers cold-compiling at once
# (the compile storm).  Set via env BEFORE `import jax` so parent and spawn workers all use it.
os.environ.setdefault('JAX_COMPILATION_CACHE_DIR', os.environ.get('JAX_CACHE_DIR')
                      or os.path.join(os.environ.get('SCRATCH', '/tmp'), 'jax_synth_cache'))
os.environ.setdefault('JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS', '0')
os.environ.setdefault('JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES', '0')
import numpy as np, jax, multiprocessing as mp
jax.config.update('jax_enable_x64', True)
from varma import synth_dgp as O; from varma import core as V; from varma import hr_pilot as HP; from varma import grid_cv as GC
P, Q, M, H = O.P, O.Q, O.M, O.H_MAX
D_VALUES = [int(x) for x in os.environ.get('D_VALUES', '10,20,40').split(',')]
# T SCALES WITH d.  Parameters are (p+q)d^2 = 4d^2 and the scalar sample is N*d with
# N = window - m, so the information ratio N*d/(4d^2) = N/(4d) is constant only when T ~ d.
# The old fixed grid confounded dimension with sample size: d=10,T=200 gave N/(4d)=3.5 while
# d=40,T=200 gave 0.63 -- fewer observations than parameters, which is why that cell was
# unusable (7.12 oracle-relative, seeds 1.7-16.8).  These ladders hold the ratio at ~4/8/16
# for every d.  Per-iteration cost is independent of T (Parseval sufficient statistics), so
# the long series cost no more per step than the short ones.
_T_DEFAULT = {10: [200, 400, 800], 20: [400, 800, 1600], 40: [800, 1600, 3200]}
_T_ENV = os.environ.get('T_BY_D', '')        # e.g. "10:200,400;20:400,800" ; overrides the default
T_BY_D = ({int(k): [int(t) for t in v.split(',')]
           for k, v in (kv.split(':') for kv in _T_ENV.split(';') if kv)} if _T_ENV else _T_DEFAULT)
if os.environ.get('T_VALUES'):               # legacy flat grid: same T list for every d
    T_BY_D = {d: [int(x) for x in os.environ['T_VALUES'].split(',')] for d in (10, 20, 40)}


def t_values(d):
    """T ladder for this dimension (falls back to the d=40 ladder for unlisted d)."""
    return T_BY_D.get(d, T_BY_D[max(T_BY_D)])


T_VALUES = sorted({t for d in (10, 20, 40) for t in T_BY_D.get(d, [])})   # union, for messages only
SEEDS = list(range(int(os.environ.get('NSEED', '8'))))
REGIME = os.environ.get('REGIME', 'dense')                     # 'dense' | 'sparse' (calibrated scales)
#  sigma selection: dyadic grid (grid_cv.py); IW prior nu_0 = d+4 (finite 2nd moments), set per-cell
VAL_FRAC = float(os.environ.get('VAL_FRAC', '0.20'))
CV_MAXITER = int(os.environ.get('CV_MAXITER', '2000'))        # inner L-BFGS during the 60 NM evals
REFIT_MAXITER = int(os.environ.get('REFIT_MAXITER', '2000')) # final full-window fit (same budget, no heavy refit)
MK_CHAINS = int(os.environ.get('MK_CHAINS', '10')); MK_BURNIN = int(os.environ.get('MK_BURNIN', '2000'))
MK_SAMPLES = int(os.environ.get('MK_SAMPLES', '2000')); MK_H = float(os.environ.get('MK_H', '0.25'))
MK_ADAPT_H = os.environ.get('MK_ADAPT_H', '1') == '1'; MK_H_INIT = float(os.environ.get('MK_H_INIT', '1.0'))
MK_PRECOND = os.environ.get('MK_PRECOND', 'full')            # 'full' (exact Hessian, sqrt whitening) | 'diag'
POOL = int(os.environ.get('POOL', '8'))
ESTS = [e for e in os.environ.get('ESTS', 'rls,jmap,bigtime,tmean,rw').split(',') if e]
ORDER = ['theta_diag', 'theta_off', 'phi_diag', 'phi_off']
OUT = os.environ.get('OUT', 'synth_orch_pll.npz')
NU0_ENV = os.environ.get('NU0', '')          # '' -> default d+4 (IW(I_d,d+4)); NU0=0 + PSI0=zero -> Jeffreys IW(0,0)
PSI0_KIND = os.environ.get('PSI0', 'eye')    # 'eye' -> Psi_0 = I_d ; 'zero' -> Psi_0 = 0
PSI0_SCALE = float(os.environ.get('PSI0_SCALE', '1.0'))   # scalar x scale matrix; PSI0_SCALE=3 -> IW(3 I_d, .) (mean I_d at nu0=d+4)


def _prior(d):                               # (Psi_0, nu_0) for the IW(Sigma) prior; env-configurable, used at ALL sites
    Psi0 = np.zeros((d, d)) if PSI0_KIND == 'zero' else PSI0_SCALE * np.eye(d)
    return Psi0, (float(NU0_ENV) if NU0_ENV != '' else float(d + 4))


def _sim(d, T, s):
    z, torg, Phi, Th, sd, a = O.simulate(d, T, s, regime=REGIME)
    return z, torg, O.exact_oracle_fmse(a, Phi, Th, sd, torg, per_horizon=True)


def _naive(z, T, torg, orac):
    org = np.asarray(torg); c = z[:T].mean(0)
    tm = np.array([np.mean((c[None] - z[org + h]) ** 2) for h in range(1, H + 1)]) / orac
    rw = np.array([np.mean((z[org] - z[org + h]) ** 2) for h in range(1, H + 1)]) / orac
    return tm, rw


def _jmap_worker(cell):                                       # mp.Pool target: RLS/JMAP grid-CV + naive for one (d,T,seed)
    d, T, s = cell; z, torg, orac = _sim(d, T, s)
    WFIT = int(round((1 - VAL_FRAC) * T)); val_org = list(range(WFIT, T - H)); res = {}; sig = None; xs = {}
    x_pilot = HP.pilot_x0(np.asarray(z[:WFIT]), P, Q, 0, 0, 0, 0, None)   # HR pilot (CV-train only)
    for meth in ('rls', 'jmap'):                              # independent fits, both from the pilot
        if meth not in ESTS:
            continue
        A, _, info = GC.grid_select(z, None, P, Q, 0, 0, 0, 0, M, T, WFIT, val_org, method=meth,
                                    Psi_0=_prior(d)[0], nu_0=_prior(d)[1], h_max=H,
                                    maxiter=CV_MAXITER, refit=True,
                                    refit_maxiter=REFIT_MAXITER, x0=x_pilot)
        res[meth] = O._fmse(z, np.asarray(A), torg, per_horizon=True) / orac
        xs[meth] = np.asarray(info['x'])                      # fitted PAR params
        if meth == 'jmap':
            sig = info['sigma']
    if 'tmean' in ESTS or 'rw' in ESTS:
        tm, rw = _naive(z, T, torg, orac)
        if 'tmean' in ESTS: res['tmean'] = tm
        if 'rw' in ESTS: res['rw'] = rw
    return cell, res, sig, xs


def _refit_worker(args):                                     # mp.Pool: JMAP final MAP refit from the FROZEN CV sigma (one cell)
    d, T, s, sig = args
    z, torg, orac = _sim(d, T, s)
    A, _, _ = V.seasonal_varmax_map(z, None, P, Q, 0, 0, 0, 0, M, T, H, sigma=sig, method='jmap',
                                    Psi_0=_prior(d)[0], nu_0=_prior(d)[1], pin_lag1=True, phi1_var=4.0, th1_var=4.0,
                                    maxiter=REFIT_MAXITER, maxcor=100)
    return (d, T, s), O._fmse(z, np.asarray(A), torg, per_horizon=True) / orac


def _bigtime_worker(cell):
    d, T, s = cell
    import synth_bigtime_pll as BT
    z, torg, orac = _sim(d, T, s); WFIT = int(round((1 - VAL_FRAC) * T))
    val_org = list(range(WFIT, T - H)); VALID = np.ones((len(z), d), bool)
    try:
        return cell, np.asarray(BT.bigtime_orel(z, torg, orac, WFIT, val_org, VALID, d, H, M,
                                                bt_dir=os.path.join(os.environ.get('SCRATCH', '/tmp'), f"synth_btvar_d{d}_T{T}_s{s}")))
    except Exception as e:
        print(f"  [bigtime skipped d{d} T{T} s{s}: {e}]", flush=True); return cell, None


def _agg(per):                                                # {est:[per-h arrays]} -> {est:(havg, se, h1, A)}
    row = {}
    for e, lst in per.items():
        if not lst:
            continue
        A = np.stack(lst); hav = A.mean(1)
        row[e] = (float(hav.mean()), float(hav.std(ddof=1) / np.sqrt(len(hav))) if len(hav) > 1 else 0.0,
                  float(A[:, 0].mean()), A)
    return row


def _merge_save(store):
    merged = dict(np.load(OUT, allow_pickle=True)) if os.path.exists(OUT) else {}
    merged.update(store); np.savez(OUT, **merged)


def _dm_synth():                                              # Diebold-Mariano over seeds, per (d,T) cell
    try:
        from varma import dm_report
        for d in D_VALUES:
            for T in t_values(d):
                dm_report.report_synth(OUT, d, T, label=f'tab:synth_dm_d{d}_T{T}')
    except Exception as e:
        print(f"  [dm_report skipped: {e}]", flush=True)


def _prewarm():
    """Compile + disk-cache the per-d L-BFGS executables ONCE in the parent, so the spawn workers LOAD
    them from the persistent cache instead of all cold-compiling simultaneously (the compile storm).
    The heavy _sx_map_core compile depends only on (M, d, method, maxiter, maxcor) -- NOT on T or the
    data values -- so a ONE-POINT grid on a short series triggers exactly the right
    executables (CV maxiter=CV_MAXITER and refit maxiter=REFIT_MAXITER, per method) and caches them."""
    meths = [m for m in ('jmap', 'rls') if m in ESTS]
    if not meths:
        return
    Tw = max(3 * M, 160)
    for d in D_VALUES:
        t0 = time.time(); z, _, _ = _sim(d, Tw, 0)
        WFIT = int(round((1 - VAL_FRAC) * Tw)); val_org = list(range(WFIT, Tw - H))
        for meth in meths:
            GC.grid_select(z, None, P, Q, 0, 0, 0, 0, M, Tw, WFIT, val_org, method=meth,
                           Psi_0=_prior(d)[0], nu_0=_prior(d)[1], h_max=H, grid=GC.GRID[:1],
                           maxiter=CV_MAXITER, refit=True, refit_maxiter=REFIT_MAXITER)
        print(f"  [prewarm] d={d} compiled+cached ({'/'.join(meths)}) ({time.time()-t0:.0f}s)", flush=True)


def main():
    sig_path = OUT.replace('.npz', '_sigma.npz')
    print(f"=== SYNTH orchestrator (general API, PLL-CV) [STAGE={STAGE}] | d={D_VALUES} T_by_d={ {d: t_values(d) for d in D_VALUES} } "
          f"seeds={len(SEEDS)} | {','.join(ESTS)} ===", flush=True)
    cells = [(d, T, s) for d in D_VALUES for T in t_values(d) for s in SEEDS]

    if STAGE == 'bigtime':
        t0 = time.time(); got = {}
        with mp.get_context('spawn').Pool(min(POOL, len(cells))) as pool:
            for cell, r in pool.imap_unordered(_bigtime_worker, cells):
                got[cell] = r
        store = {}
        for d in D_VALUES:
            for T in t_values(d):
                lst = [got[(d, T, s)] for s in SEEDS if got.get((d, T, s)) is not None]
                if lst:
                    row = _agg({'bigtime': lst}); store[f'bigtime_d{d}_T{T}'] = row['bigtime'][3]
                    print(f"  d={d} T={T}: bigtime={row['bigtime'][0]:.3f}±{row['bigtime'][1]:.3f}", flush=True)
        _merge_save(store); print(f"  merged bigtime into {OUT} ({time.time()-t0:.0f}s)", flush=True); return

    if STAGE == 'refit':                                     # JMAP final MAP refit from the FROZEN CV sigma (no re-selection)
        sd_ = dict(np.load(sig_path, allow_pickle=True)); ORD = list(sd_['ORDER'])
        old = dict(np.load(OUT, allow_pickle=True)) if os.path.exists(OUT) else {}
        cells_sig = [(d, T, s, {ORD[i]: float(sd_[f'sig_d{d}_T{T}_s{s}'][i]) for i in range(len(ORD))})
                     for d in D_VALUES for T in t_values(d) for s in SEEDS]
        tpw = time.time(); _prewarm(); print(f"  prewarm done ({time.time()-tpw:.0f}s)", flush=True)
        t0 = time.time(); res = {}
        with mp.get_context('spawn').Pool(min(POOL, len(cells_sig))) as pool:
            for cell, perh in pool.imap_unordered(_refit_worker, cells_sig):
                res[cell] = perh
        store = {}
        for d in D_VALUES:
            for T in t_values(d):
                row = _agg({'jmap': [res[(d, T, s)] for s in SEEDS]}); store[f'jmap_d{d}_T{T}'] = row['jmap'][3]
                ov = old.get(f'jmap_d{d}_T{T}'); owas = (float(np.asarray(ov).mean(1).mean()) if ov is not None else float('nan'))
                print(f"  d={d} T={T}: jmap(refit)={row['jmap'][0]:.4f}±{row['jmap'][1]:.4f}  (was {owas:.4f})", flush=True)
        _merge_save(store); print(f"  merged refit jmap into {OUT} ({time.time()-t0:.0f}s)", flush=True); return

    # ---- STAGE jmap / all : mp.Pool RLS/JMAP grid-CV + naive ----
    tpw = time.time(); _prewarm()                             # warm the persistent compile cache (parent, single proc)
    print(f"  prewarm done ({time.time()-tpw:.0f}s); launching {min(POOL, len(cells))}-worker pool", flush=True)
    t0 = time.time(); results = {}; sig_store = {}; par_store = {}; store = {}
    need_d = {d: len(t_values(d)) * len(SEEDS) for d in D_VALUES}   # per-d: its own T ladder
    done_d = {d: 0 for d in D_VALUES}

    def _flush_d(d):                                          # all cells of one dimension complete -> aggregate + RECORD
        for T in t_values(d):
            per = {e: [] for e in ESTS if e in ('rls', 'jmap', 'tmean', 'rw')}
            for s in SEEDS:
                for e, v in results[(d, T, s)].items():
                    per[e].append(v)
            row = _agg(per)
            for e in row:
                store[f'{e}_d{d}_T{T}'] = row[e][3]
            print(f"  d={d} T={T}:  " + "  ".join(f"{e}={row[e][0]:.3f}±{row[e][1]:.3f}" for e in ESTS if e in row), flush=True)
        merged_ = dict(np.load(OUT, allow_pickle=True)) if os.path.exists(OUT) else {}   # MERGE: keep bigtime keys
        merged_.update(store)
        np.savez(OUT, **merged_)
        np.savez(sig_path, **sig_store, ORDER=np.array(ORDER, dtype=object))
        np.savez(OUT.replace('.npz', '_params.npz'), **par_store)
        print(f"  [d={d} complete] recorded results -> {OUT} (+sigma/params) ({time.time()-t0:.0f}s)", flush=True)

    with mp.get_context('spawn').Pool(min(POOL, len(cells))) as pool:
        for cell, res, sig, xs in pool.imap_unordered(_jmap_worker, cells):
            results[cell] = res
            if sig is not None:
                sig_store[f'sig_d{cell[0]}_T{cell[1]}_s{cell[2]}'] = np.array([sig[k] for k in ORDER])
            for meth, xv in xs.items():                       # fitted PAR params per (est, cell) -> <OUT>_params.npz
                par_store[f'xopt_{meth}_d{cell[0]}_T{cell[1]}_s{cell[2]}'] = xv
            done_d[cell[0]] += 1
            if done_d[cell[0]] == need_d[cell[0]]:
                _flush_d(cell[0])
    print(f"  jmap pool done ({time.time()-t0:.0f}s; {len(cells)} cells)", flush=True)
    merged = dict(np.load(OUT, allow_pickle=True)) if os.path.exists(OUT) else {}   # MERGE: keep bigtime keys
    merged.update(store)
    merged['D_VALUES'] = np.array(D_VALUES); merged['T_VALUES'] = np.array(T_VALUES); merged['n_seed'] = len(SEEDS)
    for _d in D_VALUES: merged[f'T_ladder_d{_d}'] = np.array(t_values(_d))   # T scales with d
    np.savez(OUT, **merged)
    np.savez(sig_path, **sig_store, ORDER=np.array(ORDER, dtype=object))
    np.savez(OUT.replace('.npz', '_params.npz'), **par_store)                       # rls+jmap fitted PAR params
    print(f"  saved {OUT} + sigma -> {sig_path} + params -> {OUT.replace('.npz', '_params.npz')}"
          + ("  (run STAGE=bigtime next)" if STAGE == 'jmap' else ""), flush=True)
    if STAGE == 'all':                                       # one-process dev run: all methods present -> DM now
        _dm_synth()


if __name__ == '__main__':
    main()
