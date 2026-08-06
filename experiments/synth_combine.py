"""Combine the per-(dgp,d,T,seed,method) npz files written by synth_cell_job.py into the
canonical campaign files, with EXACTLY the schema synth_orch_pll.py produces:

  synth_<dgp>.npz          {est}_d{d}_T{T} = (n_seed, H) per-seed oracle-normalized MSE for
                           est in rls/jmap/tmean/rw, plus PER-SEED RUNTIMES:
                             {est}_time_d{d}_T{T}    wall seconds (slowest concurrent sigma job)
                             {est}_timecpu_d{d}_T{T} total compute seconds (sum over the sigma grid)
                           est in rls/jmap/tmean/rw, + D_VALUES/T_VALUES/n_seed  (MERGE-preserves
                           existing keys, e.g. bigtime)
  synth_<dgp>_sigma.npz    sig_d{d}_T{T}_s{s} (jmap grid-CV sigma per ORDER) + ORDER
  synth_<dgp>_params.npz   xopt_{rls|jmap}_d{d}_T{T}_s{s} fitted PAR params

Usage: python synth_combine.py [dense sparse] [--outdir scratch/synth_cells] [--resultsdir .]
  --outdir      where the per-cell job npz live (input)
  --resultsdir  where synth_<dgp>{,_sigma,_params}.npz are written (output; default cwd)
Refuses to write a dgp whose job set is incomplete (prints what is missing)."""
import os, sys
import numpy as np

OUTDIR, RESDIR = os.path.join('scratch', 'synth_cells'), '.'
args = [a for a in sys.argv[1:]]
if '--outdir' in args:
    i = args.index('--outdir'); OUTDIR = args[i + 1]; args = args[:i] + args[i + 2:]
if '--resultsdir' in args:
    i = args.index('--resultsdir'); RESDIR = args[i + 1]; args = args[:i] + args[i + 2:]
os.makedirs(RESDIR, exist_ok=True)
DGPS = args or ['dense', 'sparse']
D_VALUES = [int(x) for x in os.environ.get('D_VALUES', '10,20,40').split(',')]
# T scales with d (see synth_orch_pll): information ratio N/(4d) held ~constant across dimensions.
_T_DEFAULT = {10: [200, 400, 800], 20: [400, 800, 1600], 40: [800, 1600, 3200]}
_T_ENV = os.environ.get('T_BY_D', '')
T_BY_D = ({int(k): [int(t) for t in v.split(',')]
           for k, v in (kv.split(':') for kv in _T_ENV.split(';') if kv)} if _T_ENV else _T_DEFAULT)
if os.environ.get('T_VALUES'):
    T_BY_D = {d: [int(x) for x in os.environ['T_VALUES'].split(',')] for d in (10, 20, 40)}
t_values = lambda d: T_BY_D.get(d, T_BY_D[max(T_BY_D)])
T_VALUES = sorted({t for d in (10, 20, 40) for t in T_BY_D.get(d, [])})
SEEDS = list(range(int(os.environ.get('NSEED', '8'))))
METHS = ['rls', 'jmap']

for DGP in DGPS:
    missing = [f'{DGP}_d{d}_T{T}_s{s}_{m}.npz' for d in D_VALUES for T in t_values(d) for s in SEEDS
               for m in METHS if not os.path.exists(os.path.join(OUTDIR, f'{DGP}_d{d}_T{T}_s{s}_{m}.npz'))]
    if missing:
        print(f"[{DGP}] INCOMPLETE: {len(missing)} job files missing (first: {missing[:4]}) -- skipped")
        continue
    OUT = os.path.join(RESDIR, f'synth_{DGP}.npz')
    store, sig_store, par_store = {}, {}, {}
    ORDER = None
    for d in D_VALUES:
        for T in t_values(d):
            per = {e: [] for e in ('rls', 'jmap', 'tmean', 'rw')}
            times = {m: [] for m in METHS}; times_cpu = {m: [] for m in METHS}
            for s in SEEDS:
                J = {m: np.load(os.path.join(OUTDIR, f'{DGP}_d{d}_T{T}_s{s}_{m}.npz'),
                                allow_pickle=True) for m in METHS}
                ORDER = list(J['jmap']['ORDER'])
                for m in METHS:
                    per[m].append(np.asarray(J[m]['perh']))
                    times[m].append(float(J[m]['runtime']) if 'runtime' in J[m] else np.nan)
                    # rls/jmap `runtime` is the SLOWEST sigma job's wall time (the 8 grid fits run
                    # concurrently); `runtime_cpu` is their sum, i.e. the true compute cost.
                    times_cpu[m].append(float(J[m]['runtime_cpu']) if 'runtime_cpu' in J[m]
                                        else (float(J[m]['runtime']) if 'runtime' in J[m] else np.nan))
                per['tmean'].append(np.asarray(J['jmap']['tmean']))
                per['rw'].append(np.asarray(J['jmap']['rw']))
                sig_store[f'sig_d{d}_T{T}_s{s}'] = np.asarray(J['jmap']['sigma'])
                par_store[f'xopt_jmap_d{d}_T{T}_s{s}'] = np.asarray(J['jmap']['x'])
                par_store[f'xopt_rls_d{d}_T{T}_s{s}'] = np.asarray(J['rls']['x'])
            for e in per:
                store[f'{e}_d{d}_T{T}'] = np.stack(per[e])
            for m in METHS:                                   # per-seed runtimes (seconds)
                store[f'{m}_time_d{d}_T{T}'] = np.array(times[m])          # wall (slowest concurrent job)
                store[f'{m}_timecpu_d{d}_T{T}'] = np.array(times_cpu[m])   # total compute (sum over grid)
            print(f"[{DGP}] d={d} T={T}: " + "  ".join(
                f"{e}={store[f'{e}_d{d}_T{T}'].mean(1).mean():.3f}" for e in ('rls', 'jmap')))
    merged = dict(np.load(OUT, allow_pickle=True)) if os.path.exists(OUT) else {}   # keep bigtime etc.
    merged.update(store)
    merged['D_VALUES'] = np.array(D_VALUES); merged['T_VALUES'] = np.array(T_VALUES)
    for _d in D_VALUES: merged[f'T_ladder_d{_d}'] = np.array(t_values(_d))
    merged['n_seed'] = len(SEEDS)
    np.savez(OUT, **merged)
    np.savez(OUT.replace('.npz', '_sigma.npz'), **sig_store, ORDER=np.array(ORDER, dtype=object))
    np.savez(OUT.replace('.npz', '_params.npz'), **par_store)
    print(f"[{DGP}] combined -> {OUT} (+sigma/params); keys: {len(merged)}")
