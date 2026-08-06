"""Dyadic GRID selection of the ridge sigma -- a cheap, embarrassingly parallel alternative to the
60-evaluation Nelder-Mead CV.  THE SOLE PRODUCTION SELECTOR as of 2026-07-27, for the
synthetic campaign and the real-data orchestrators alike.

The own-channel DIAGONAL groups (`*_diag`) are FIXED at `sigma_diag`; every OTHER group -- the
off-diagonal AR/MA groups AND the VARMAX exogenous groups (`B_direct`, `B_indirect`) -- shares the
single swept sigma, scanned over a dyadic ladder, by default the same 8 whole powers the synthetic
campaign uses (synth_seq.py):
    {2^1, 2^0, 2^-1, ..., 2^-6}
so the whole selection is 8 INDEPENDENT fits with no sequential dependence (NM's simplex is
inherently serial, and its 60 evaluations cannot be spread over cores).  Env SIGMA_GRID /
SIGMA_DIAG override both, so one knob changes every orchestrator at once.

WHAT THIS GIVES UP vs NM-CV.  NM searched all FOUR groups continuously from v_init within
[v_min, v_max]; the grid pins the `*_diag` groups and ties every other group (off-diagonal AR/MA
AND exogenous) together.  Fewer degrees of freedom, 8 fits instead of ~60, all independent.

NOTE on the lag-1 carve-out: `phi1_var` / `th1_var` are the lag-1 own-channel prior variances and
are passed through to _sx_groups UNCHANGED -- they are NOT tied to sigma_diag.  At the defaults
(sigma_diag=2.0, phi1_var=th1_var=4.0) they coincide, but changing sigma_diag alone does not move
them; pass phi1_var=th1_var=sigma_diag**2 explicitly if you want a uniform diagonal prior.

Scoring is the SAME out-of-sample h=1 predictive log-likelihood the retired NM-CV used --
including a custom `val_fn` (exo + missing-data mask, as Dominick's needs) -- so the two selectors
are directly comparable and swapping one for the other changes only the search, not the criterion.

grid_select(...) -> (A_yy, A_yx, info) with the same contract the retired NM-CV had
(Archive/nm_cv_retired_20260728/seasonal_varmax_nmcv.py).
"""
import os
import numpy as np
import jax.numpy as jnp

from . import core as V

# ---------------------------------------------------------------------------------------------- #
#  PARALLEL grid: the 8 sigma fits are INDEPENDENT, so run them one-per-PROCESS (one L-BFGS fit    #
#  does not parallelise past a handful of threads, so within-fit threading alone leaves a           #
#  multicore machine idle).                                                                         #
#  'spawn' (not fork) because forking a live JAX process is unsafe; a PERSISTENT pool amortises the #
#  per-worker JAX import + JIT, and the on-disk compilation cache lets workers 2..8 load rather     #
#  than recompile.  GRID_WORKERS=1 (or a val_fn that will not pickle) falls back to the sequential path.              #
# ---------------------------------------------------------------------------------------------- #
GRID_WORKERS = int(os.environ.get('GRID_WORKERS', '8'))
_POOL = None


def _get_pool(n):
    global _POOL
    if _POOL is None:
        import concurrent.futures as _cf, multiprocessing as _mp
        _POOL = _cf.ProcessPoolExecutor(max_workers=n, mp_context=_mp.get_context('spawn'))
    return _POOL


def _grid_worker(job):
    """One sigma point, in its own process.  Returns (pll, gnorm, x) -- the parent recomputes Pi for
    the winner only, so the big (m,d,d) arrays never cross the process boundary."""
    import numpy as _np, jax
    jax.config.update('jax_enable_x64', True)
    import jax.numpy as _jnp; from . import core as _V
    if job['spr_cap'] is not None:
        _V.set_spr_cap(job['spr_cap'])                       # caps are per-process globals: re-set here
    _V.set_kb_radius(job.get('kb_radius'))                   # ... and so is the K_B radius
    p, q, P, Q, s, sx, m, d, d_x = job['struct']
    groups, Dn, base = _V._sx_groups(p, q, P, Q, sx, d, d_x, job['pin_lag1'], job['phi1_var'], job['th1_var'])
    vvec = _jnp.asarray(_V._sx_vvec({g: v ** 2 for g, v in job['sigma'].items()}, groups, Dn, base))
    Z = _jnp.asarray(job['Z']); X = None if job['X'] is None else _jnp.asarray(job['X'])
    stats = _V._sx_window_stats(Z, X, m, job['win_fit'], d, d_x)
    Psi = _jnp.asarray(job['Psi_0'], _jnp.float64); nu = _jnp.asarray(float(job['nu_0']))
    x0b = _jnp.zeros(Dn) if job['x0'] is None else _jnp.asarray(_np.asarray(job['x0']), _jnp.float64)
    core = (_V._sx_map_core if job['precond_L'] is None
            else lambda *a: _V._sx_map_core_sig(*a[:12], _jnp.asarray(job['precond_L'][0]),
                                                _jnp.asarray(job['precond_L'][1]), *a[12:]))
    x, _, gn, Pyy, Pyx = core(p, q, P, Q, s, sx, m, d, d_x, job['method'], job['maxiter'], job['maxcor'],
                              *stats, Psi, nu, vvec, x0b)
    Sig = _V._sx_resid_cov(p, q, P, Q, s, sx, m, d, d_x, *stats, Pyy, Pyx)
    if job.get('val_fn') is not None:                        # custom criterion (exo + missing-data mask)
        A_yy, A_yx = _V._compute_A_from_Pi_varmax(Pyy, Pyx, 1, m, d, d_x)
        pll = float(job['val_fn'](_np.asarray(A_yy), (_np.asarray(A_yx) if d_x > 0 else None), _np.asarray(Sig)))
    else:
        A1 = _V._compute_A_from_Pi_varmax(Pyy, Pyx, 1, m, d, d_x)[0][0]
        idxM = _jnp.arange(m); valo = _jnp.asarray(_np.asarray(job['val_origins']))
        pll = float(_V._sx_val_pll(A1, Sig, Z[valo[:, None] - idxM[None, :]], Z[valo + 1]))
    return float(pll), float(gn), _np.asarray(x)

_G = os.environ.get('SIGMA_GRID', '')
GRID = (tuple(float(x) for x in _G.split(',')) if _G else
        tuple(2.0 ** e for e in range(1, -7, -1)))             # 2 .. 2^-6 (8 points), matches synth
SIGMA_DIAG = float(os.environ.get('SIGMA_DIAG', '2.0'))


def grid_select(Z, X, p, q, P, Q, s, sx, m, window, win_fit, val_origins, *, method='jmap',
                Psi_0, nu_0, pin_lag1=True, phi1_var=4.0, th1_var=4.0, h_max=1, grid=GRID,
                sigma_diag=None, pin_groups=None, maxiter=2000, maxcor=100, refit_maxiter=None,
                refit=False, x0=None, precond_L=None, val_fn=None, verbose=False):
    Z = jnp.asarray(Z); d = Z.shape[1]; d_x = 0 if X is None else int(np.asarray(X).shape[1])
    groups, Dn, base = V._sx_groups(p, q, P, Q, sx, d, d_x, pin_lag1, phi1_var, th1_var)
    stats_fit = V._sx_window_stats(Z, X, m, win_fit, d, d_x)
    Psi = jnp.asarray(Psi_0, jnp.float64); nu = jnp.asarray(float(nu_0))
    x0b = jnp.zeros(Dn) if x0 is None else jnp.asarray(np.asarray(x0), jnp.float64)
    sigma_diag = SIGMA_DIAG if sigma_diag is None else float(sigma_diag)
    if val_fn is None:                                         # built-in units-only h=1 PLL on val_origins
        idxM = jnp.arange(m); valo = jnp.asarray(np.asarray(val_origins))
        Zlag = Z[valo[:, None] - idxM[None, :]]; Ztgt = Z[valo + 1]

    def _sigma_dict(so):
        """PINNED groups -> sigma_diag ; every OTHER group -> the swept sigma_off.

        The rule is stated on the PINNED set, not on a name substring.  The earlier
        `so if 'off' in g else sigma_diag` heuristic silently pinned the VARMAX EXOGENOUS groups
        (`B_direct`, `B_indirect`) at sigma_diag, because they have no 'off' in the name -- so on
        Dominick's the price-coefficient prior was frozen at 2.0 and never selected, while NM-60
        had searched it.  Only the own-channel DIAGONAL groups (`*_diag`) should be pinned; the
        off-diagonal AR/MA groups and the exogenous groups are all swept together.
        Pass `pin_groups` explicitly to override (e.g. () to sweep everything)."""
        pin = {g for g in groups if g.endswith('_diag')} if pin_groups is None else set(pin_groups)
        return {g: (float(sigma_diag) if g in pin else so) for g in groups}

    def _score(so):                                            # one INDEPENDENT grid point
        vd = {g: v ** 2 for g, v in _sigma_dict(so).items()}
        vvec = jnp.asarray(V._sx_vvec(vd, groups, Dn, base))
        core = (V._sx_map_core if precond_L is None
                else lambda *a: V._sx_map_core_sig(*a[:12], precond_L[0], precond_L[1], *a[12:]))
        x, _, gn, Pyy, Pyx = core(p, q, P, Q, s, sx, m, d, d_x, method, maxiter, maxcor,
                                  *stats_fit, Psi, nu, vvec, x0b)
        Sig = V._sx_resid_cov(p, q, P, Q, s, sx, m, d, d_x, *stats_fit, Pyy, Pyx)
        if val_fn is not None:                                 # custom criterion (exo + missing-data mask)
            A_yy, A_yx = V._compute_A_from_Pi_varmax(Pyy, Pyx, 1, m, d, d_x)
            pll = float(val_fn(np.asarray(A_yy), (np.asarray(A_yx) if d_x > 0 else None), np.asarray(Sig)))
        else:
            A1 = V._compute_A_from_Pi_varmax(Pyy, Pyx, 1, m, d, d_x)[0][0]
            pll = float(V._sx_val_pll(A1, Sig, Zlag, Ztgt))
        return pll, float(gn), x, Pyy, Pyx

    scores, fits = [], {}
    _picklable = val_fn is None
    if val_fn is not None:                                     # a closure cannot cross a spawn boundary;
        import pickle                                          # a module-level callable/instance can
        try:
            pickle.dumps(val_fn); _picklable = True
        except Exception:
            _picklable = False
    _par = (GRID_WORKERS > 1 and _picklable and len(grid) > 1)
    if _par:                                                   # one PROCESS per sigma point
        jobs = [dict(struct=(p, q, P, Q, s, sx, m, d, d_x), sigma=_sigma_dict(so),
                     Z=np.asarray(Z), X=(None if X is None else np.asarray(X)), win_fit=win_fit,
                     val_origins=np.asarray(val_origins), Psi_0=np.asarray(Psi_0), nu_0=float(nu_0),
                     pin_lag1=pin_lag1, phi1_var=phi1_var, th1_var=th1_var, method=method,
                     maxiter=maxiter, maxcor=maxcor, x0=(None if x0 is None else np.asarray(x0)),
                     precond_L=(None if precond_L is None else (np.asarray(precond_L[0]), np.asarray(precond_L[1]))),
                     val_fn=val_fn, spr_cap=V._SPR_CAP, kb_radius=V._KB_RADIUS) for so in grid]
        try:
            out = list(_get_pool(min(GRID_WORKERS, len(grid))).map(_grid_worker, jobs))
        except Exception as e:                                 # any pool failure -> sequential, never fatal
            print(f"    [grid_cv] parallel grid failed ({type(e).__name__}: {e}); falling back to sequential",
                  flush=True)
            _par = False
        if _par:
            for so, (pll, gn, xw) in zip(grid, out):
                scores.append((pll, so, gn)); fits[so] = (xw, gn, None, None)
                if verbose:
                    print(f"    grid sigma_off={so:.6g}: pll={pll:.4f} |g|={gn:.1e}", flush=True)
    if not _par:
        for so in grid:
            pll, gn, x, Pyy, Pyx = _score(so)
            scores.append((pll, so, gn)); fits[so] = (x, gn, Pyy, Pyx)
            if verbose:
                print(f"    grid sigma_off={so:.6g}: pll={pll:.4f} |g|={gn:.1e}", flush=True)
    best_pll, best_so, _ = min(scores, key=lambda t: t[0])
    best_sigma = _sigma_dict(best_so)
    info = dict(sigma=best_sigma, sigma_off=best_so, val_pll=best_pll, nfev=len(grid),
                grid=[(so, pll) for pll, so, _ in scores], groups=list(groups), d_x=d_x, method=method)
    if not refit:                                              # NO refit: the winning grid fit IS the model
        xb, gnb, Pyy, Pyx = fits[best_so]
        if Pyy is None:                                        # parallel path returned x only: rebuild Pi here
            Pyy, Pyx = V._sx_pi_from_state(jnp.asarray(xb), p, q, P, Q, s, sx, m, d, d_x)
        A_yy, A_yx = V._compute_A_from_Pi_varmax(Pyy, Pyx, h_max, m, d, d_x)
        info['gnorm'] = float(gnb); info['x'] = np.asarray(xb)
        return np.asarray(A_yy), (np.asarray(A_yx) if d_x > 0 else None), info
    A_yy, A_yx, fit_info = V.seasonal_varmax_map(Z, X, p, q, P, Q, s, sx, m, window, h_max,
                                                 sigma=best_sigma, method=method, Psi_0=Psi_0,
                                                 nu_0=nu_0, pin_lag1=pin_lag1, phi1_var=phi1_var,
                                                 th1_var=th1_var, maxiter=(refit_maxiter or maxiter),
                                                 maxcor=maxcor, x0=x0, precond_L=precond_L)
    info['gnorm'] = fit_info['gnorm']; info['x'] = fit_info['x']
    return A_yy, A_yx, info
