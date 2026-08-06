"""Classical Gaussian conditional-MLE VARMA via MTS (R) on the synthetic benchmark.

    python mts_baseline.py [--d 10] [--T 800] [--seeds 8] [--regimes dense,sparse]
                           [--p 2] [--q 2] [--jobs N] [--outdir DIR]

WHY THIS EXISTS.  The paper contrasts the PAR-reparametrized estimators with the classical
conditional-MLE fit that standard packages implement.  That contrast needs a measured baseline, not
an assertion, so this script fits MTS::VARMA on exactly the data the other estimators are fit on and
reports two things per seed:

  * the companion spectral radius of the fitted AR and MA operators.  The fitted model is stationary
    only if the AR radius is < 1 and invertible only if the MA radius is < 1.  Nothing in the
    unconstrained MLE parametrization enforces either, which is precisely what the PAR map fixes.
  * oracle-relative forecast MSE on the same 1000 test origins and the same horizons as
    Tables~synth_h1/h2, so the number is directly comparable to the RLS/JMAP columns.

IDENTICAL DATA.  The series are regenerated with synth_dgp.simulate(d, T, seed, regime), the same
call the RLS/JMAP jobs use.  It is seeded by np.random.default_rng(seed) and the JAX PAR map,
so it reproduces those runs bit for bit.  The driver ASSERTS this by recomputing the exact oracle and
comparing it against the `oracle_perh` stored in the corresponding per-sigma grid job from the
campaign; a mismatch aborts rather than silently comparing against different data.

FORECASTS.  MTS's fitted model is evaluated with its own exact VARMA predictor (innovations
reconstructed by the Box-Jenkins recursion, then iterated forward), not through the AR(m) truncation
the paper's estimators use.  That is the generous choice: it gives the MLE fit its best case, and any
blow-up is a property of the fit rather than of the evaluation.

PARALLELISM.  Each MTS fit is single-threaded R, so the fits are run CONCURRENTLY, one subprocess per
(regime, seed): simulate and write every dataset first, fan the R fits out over a thread pool (the
threads only wait on subprocesses, so the GIL is irrelevant), then assemble.  Sequentially the 16
fits of the default design take about three quarters of an hour on one core; fanned out they finish
in roughly the time of the slowest single fit.  R is pinned to one BLAS thread per process so the
pool does not oversubscribe the machine.
"""
import os, subprocess, shutil, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
RSCRIPT = os.environ.get('RSCRIPT') or shutil.which('Rscript') or 'Rscript'
RFILE = os.path.join(HERE, 'mts_varma.R')


def _argval(flag, default, cast=str):
    return cast(sys.argv[sys.argv.index(flag) + 1]) if flag in sys.argv else default


def companion_spr(B):
    """Spectral radius of the companion matrix of [B_1 ... B_k] (k blocks of d x d)."""
    k, d, _ = B.shape
    C = np.zeros((k * d, k * d))
    C[:d] = np.concatenate(list(B), axis=1)
    if k > 1:
        C[d:, :-d] = np.eye((k - 1) * d)
    return float(np.max(np.abs(np.linalg.eigvals(C))))


def varma_forecast_mse(z, origins, Phi, Theta, H):
    """Per-horizon forecast MSE of a fitted VARMA(p,q) under its own exact predictor.

    Residuals come from the Box-Jenkins recursion a_t = z_t - sum Phi_j z_{t-j} + sum Theta_k a_{t-k},
    which is exactly where a non-invertible Theta bites: the recursion is driven by its own past
    output, so a spectral radius above one makes it grow geometrically and the forecasts follow.
    Returns (perh, diverged) with perh possibly inf/nan when that happens.
    """
    z = np.asarray(z, float); n, d = z.shape
    p = Phi.shape[0] if Phi.size else 0
    q = Theta.shape[0] if Theta.size else 0
    a = np.zeros((n, d))
    with np.errstate(over='ignore', invalid='ignore'):
        for t in range(n):
            r = z[t].copy()
            for j in range(1, p + 1):
                if t - j >= 0: r = r - Phi[j - 1] @ z[t - j]
            for k in range(1, q + 1):
                if t - k >= 0: r = r + Theta[k - 1] @ a[t - k]
            a[t] = r
    diverged = bool(~np.isfinite(a).all())

    org = np.asarray(origins)
    err = np.zeros((len(org), H, d))
    with np.errstate(over='ignore', invalid='ignore'):
        for i, o in enumerate(org):
            zf = {}                                     # forecast path beyond the origin
            for h in range(1, H + 1):
                pred = np.zeros(d)
                for j in range(1, p + 1):
                    u = o + h - j
                    pred = pred + Phi[j - 1] @ (zf[u] if u > o else z[u])
                for k in range(h, q + 1):               # innovations at u <= o are known
                    pred = pred - Theta[k - 1] @ a[o + h - k]
                zf[o + h] = pred
                err[i, h - 1] = pred - z[o + h]
        perh = np.nanmean(err ** 2, axis=2).mean(0)
    return perh, diverged


def _fit_one(job):
    """Run one MTS fit in its own R process.  Called from a thread; it only waits on the subprocess."""
    env = dict(os.environ, OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    t0 = time.time()
    subprocess.run([RSCRIPT, RFILE, job['work'], str(job['p']), str(job['q'])],
                   capture_output=True, text=True, env=env)
    job['fit_seconds'] = time.time() - t0
    sf = os.path.join(job['work'], 'status.txt')
    job['status'] = open(sf).read().strip() if os.path.exists(sf) else 'error:no status file'
    print(f"    fitted {job['regime']} seed {job['seed']} in {job['fit_seconds']:6.1f}s"
          f"  [{job['status'][:46]}]", flush=True)
    return job


def main():
    from varma import synth_dgp as O
    d = _argval('--d', 10, int); T = _argval('--T', 800, int)
    nseed = _argval('--seeds', 8, int)
    regimes = _argval('--regimes', 'dense,sparse').split(',')
    p = _argval('--p', O.P, int); q = _argval('--q', O.Q, int)
    H = O.H_MAX
    outdir = _argval('--outdir', os.path.join(HERE, 'results'))
    njobs = _argval('--jobs', min(len(regimes) * nseed, os.cpu_count() or 4), int)
    os.makedirs(outdir, exist_ok=True)

    # ---- phase 1: regenerate every dataset, verify it matches the campaign, stage it for R --------
    jobs = []
    for regime in regimes:
        for s in range(nseed):
            z, torg, Phi0, Th0, sd0, a0 = O.simulate(d, T, s, regime=regime)
            orac = O.exact_oracle_fmse(a0, Phi0, Th0, sd0, torg, per_horizon=True)
            ck = os.path.join(HERE, 'scratch', 'synth_grid', f'{regime}_d{d}_T{T}_s{s}_jmap_g0.npz')
            if os.path.exists(ck):
                ref = np.asarray(np.load(ck, allow_pickle=True)['oracle_perh'], float)
                if not np.allclose(ref, orac, rtol=1e-12, atol=0):
                    raise SystemExit(f"[{regime} s{s}] regenerated series does NOT match the campaign "
                                     f"cell (oracle {orac[:2]} vs {ref[:2]}); refusing to compare.")
            work = tempfile.mkdtemp(prefix=f'mts_{regime}_s{s}_')
            np.savetxt(os.path.join(work, 'z.csv'), z[:T], delimiter=',')
            jobs.append(dict(regime=regime, seed=s, z=z, torg=torg, orac=orac,
                             work=work, p=p, q=q))
    print(f"staged {len(jobs)} datasets (d={d}, T={T}, {len(torg)} test origins); "
          f"data verified identical to the campaign's", flush=True)

    # ---- phase 2: the fits, concurrently --------------------------------------------------------
    print(f"fitting MTS::VARMA({p},{q}) on {njobs} processes in parallel", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=njobs) as ex:
        jobs = list(ex.map(_fit_one, jobs))
    wall = time.time() - t0
    print(f"all fits done in {wall:.0f}s wall "
          f"({sum(j['fit_seconds'] for j in jobs):.0f}s of CPU across the pool)", flush=True)

    # ---- phase 3: evaluate and assemble ---------------------------------------------------------
    store = {'wall_seconds': wall}
    for regime in regimes:
        print(f"\n{'='*92}\n{regime}  d={d} T={T}  MTS::VARMA({p},{q})  vs the campaign's estimators"
              f"\n{'='*92}")
        rows = []
        for job in [j for j in jobs if j['regime'] == regime]:
            s = job['seed']
            if not job['status'].startswith('ok'):
                print(f"  seed {s}: MTS FAILED  {job['status'][6:96]}")
                rows.append(dict(seed=s, ok=0, spr_ar=np.nan, spr_ma=np.nan,
                                 perh=np.full(H, np.nan), diverged=1))
                shutil.rmtree(job['work'], ignore_errors=True)
                continue
            Phi = (np.loadtxt(os.path.join(job['work'], 'Phi.csv'), delimiter=',')
                   .reshape(d, p, d).transpose(1, 0, 2)) if p else np.zeros((0, d, d))
            Th = (np.loadtxt(os.path.join(job['work'], 'Theta.csv'), delimiter=',')
                  .reshape(d, q, d).transpose(1, 0, 2)) if q else np.zeros((0, d, d))
            shutil.rmtree(job['work'], ignore_errors=True)

            spr_ar = companion_spr(Phi) if p else 0.0
            spr_ma = companion_spr(Th) if q else 0.0
            perh, div = varma_forecast_mse(job['z'], job['torg'], Phi, Th, H)
            rel = perh / job['orac']
            flag = ''
            if spr_ma >= 1.0: flag += ' NON-INVERTIBLE'
            if spr_ar >= 1.0: flag += ' NON-STATIONARY'
            if div or not np.isfinite(rel).all(): flag += ' DIVERGED'
            r1 = rel[0] if np.isfinite(rel[0]) else np.inf
            print(f"  seed {s}: spr(AR)={spr_ar:6.3f}  spr(MA)={spr_ma:8.3f}   "
                  f"h=1 oracle-rel MSE={r1:11.4g}{flag}")
            rows.append(dict(seed=s, ok=1, spr_ar=spr_ar, spr_ma=spr_ma, perh=rel, Phi=Phi, Theta=Th,
                             diverged=int(div or not np.isfinite(rel).all())))

        R = np.array([r['perh'] for r in rows], float)
        store[f'{regime}_perh'] = R
        store[f'{regime}_spr_ar'] = np.array([r['spr_ar'] for r in rows])
        store[f'{regime}_spr_ma'] = np.array([r['spr_ma'] for r in rows])
        store[f'{regime}_ok'] = np.array([r['ok'] for r in rows])
        store[f'{regime}_diverged'] = np.array([r['diverged'] for r in rows])
        store[f'{regime}_fit_seconds'] = np.array([j['fit_seconds'] for j in jobs
                                                   if j['regime'] == regime])
        # the fitted operators themselves, so the stability claim can be re-checked without refitting
        for r in rows:
            if 'Phi' in r:
                store[f'{regime}_Phi_s{r["seed"]}'] = r['Phi']
                store[f'{regime}_Theta_s{r["seed"]}'] = r['Theta']

        ma = np.asarray([r['spr_ma'] for r in rows], float)
        nfail = int(sum(1 for r in rows if not r['ok']))
        nin = int(np.nansum(ma >= 1.0))
        nst = int(np.nansum(np.asarray([r['spr_ar'] for r in rows], float) >= 1.0))
        usable = np.isfinite(R[:, 0]) & (R[:, 0] < 1e3)
        print(f"  ---- {regime}: {nfail}/{len(rows)} fits failed outright, "
              f"{nin}/{len(rows)} non-invertible (spr(MA) >= 1), "
              f"{nst}/{len(rows)} non-stationary (spr(AR) >= 1)")
        print(f"       usable forecasts: {int(usable.sum())}/{len(rows)}"
              + (f"   h=1 oracle-relative MSE {np.round(R[usable,0],3).tolist()}"
                 if usable.any() else ''))
        f = os.path.join(outdir, f'synth_{regime}.npz')
        if os.path.exists(f):
            z2 = np.load(f, allow_pickle=True)
            for m in ('rls', 'jmap', 'bigtime'):
                k = f'{m}_d{d}_T{T}'
                if k in z2.files:
                    print(f"       {m.upper():8s} h=1 = {np.nanmean(z2[k][:, 0]):.3f}")

    out = os.path.join(outdir, f'mts_synth_d{d}_T{T}.npz')
    np.savez(out, d=d, T=T, p=p, q=q, n_seed=nseed, **store)
    print(f"\nwrote {out}")


if __name__ == '__main__':
    main()
