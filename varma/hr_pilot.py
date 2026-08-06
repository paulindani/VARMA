"""Hannan-Rissanen initial estimator with T-adaptive stability clamping.

Consistent, non-iterative pilot for the (seasonal) VARMA(X) fits: replaces the zeros start of
every RLS/JMAP L-BFGS solve with a point that is O_p(T^{-1/2}) from the truth, so a modest
iteration budget converges where a zeros start cannot (the d=40 / large-T failure mode).

Stage 1  long VAR(h) ridge LS (h ~ max(10, 2(p+q+s(P+Q)))) -> in-sample residuals as innovation
         proxies a_hat_t.  Exogenous lags are included when X is given (VARX stage 1).
Stage 2  ridge LS of z_t on the regressor blocks of the multiplicative model,
             z_{t-1..p} | z_{t-s..t-Ps} | a_hat_{t-1..q} | a_hat_{t-s..t-Qs} | x_{t..t-sx+1},
         read off as  [Phi_i | Phi^(s)_k | -Theta_j | -Theta^(s)_l | B].
         For P=Q=0 this is exactly Hannan-Rissanen (Hannan & Kavalieris 1984); with seasonal
         factors it is the MAIN-EFFECTS approximation of the multiplicative model (the
         interaction lags sk+j are dropped), which is initializer-grade, not an estimator claim.

Stability  each factor stack is scaled Phi_i -> c^i Phi_i (companion eigenvalues scale EXACTLY
         by c) down to spectral radius rho_T = 1 - 1/sqrt(T).  The threshold grows to 1, so for
         any fixed stable truth the clamp is inactive with probability -> 1 and the pilot stays
         consistent WITHOUT assuming a known bound on rho_0 (a fixed 0.95 clamp is inconsistent
         whenever rho_0 > 0.95).  The rate matches the O_p(T^{-1/2}) sampling error of the
         spectral radius: the clamp binds only when the fit is within one standard error of the
         boundary.  The clamp also keeps the pilot in a compact subset of the stable set.

The clamped factors are mapped to the unconstrained PAR coordinates by numerically inverting
`varmax._par_map` (L-BFGS on ||par_map(M) - Phi||^2), and packed into the flat `_sx_*` state
[M_phi (p) | M_phi_s (P) | M_theta (q) | M_theta_s (Q) | B (sx)] of `varmax._sx_groups`.
"""
import functools
import os
import numpy as np
import jax
import jax.numpy as jnp

from .core import _par_map, _sx_groups

# 'phi'  (default) HR pilot for the AR factors, MA blocks left at zero.  Measured on the synthetic
#        DGP, HR's Phi is a good pilot (relative error 0.22-0.50, falling with T) while its Theta is
#        WORSE than zeros at every (d,T) tested (1.1 at d=10/T=800 up to 7.5 at d=40/T=200): the MA
#        coefficients are identified only through the noisy stage-1 residual proxies.
# 'full' both factors from HR.   'off'  zeros start (pre-pilot behaviour).
MODE = os.environ.get('HR_PILOT', 'phi')


# ------------------------------------------------------------------ stability ---------- #
def companion_spr(stack):
    """Spectral radius of the block companion of a (k,d,d) coefficient stack (0.0 if k==0)."""
    stack = np.asarray(stack, float)
    if stack.size == 0:
        return 0.0
    k, d, _ = stack.shape
    Cm = np.zeros((k * d, k * d))
    Cm[:d] = np.concatenate(list(stack), axis=1)
    if k > 1:
        Cm[d:, :-d] = np.eye((k - 1) * d)
    return float(np.abs(np.linalg.eigvals(Cm)).max())


def clamp_stack(stack, rho_max):
    """Phi_i -> c^i Phi_i with c = rho_max/spr (exact: roots of det(I-sum c^i Phi_i z^i) are
    z/c, so the companion spectral radius scales by exactly c).  Returns (stack, spr, c)."""
    stack = np.asarray(stack, float)
    if stack.size == 0:
        return stack, 0.0, 1.0
    spr = companion_spr(stack)
    if spr <= rho_max:
        return stack, spr, 1.0
    c = rho_max / spr
    out = np.stack([stack[i] * (c ** (i + 1)) for i in range(stack.shape[0])])
    return out, companion_spr(out), c


# ------------------------------------------------------------------ PAR inversion ------ #
@functools.lru_cache(maxsize=64)
def _inv_core(k, d, cap):
    sc = None if cap is None else jnp.asarray(cap) ** jnp.arange(1, k + 1, dtype=jnp.float64)

    def resid(M_flat, A_target):                             # invert the SCALED map when a cap is active
        A = _par_map(M_flat.reshape(k, d, d))
        if sc is not None:
            A = A * sc[:, None, None]
        return 0.5 * jnp.sum((A - A_target) ** 2)
    return jax.jit(jax.value_and_grad(resid))


def invert_par_to_M(A_target, maxiter=300, maxcor=50):
    """M with _par_map(M) ~= A_target (target must be strictly stable -- clamp first).
    Returns (M (k,d,d), residual ||par_map(M)-A||_F)."""
    from .lbfgs_mt import minimize_lbfgs_mt
    A_target = np.asarray(A_target, float)
    if A_target.size == 0:
        return A_target.reshape(0, 0, 0), 0.0
    from . import core as _V
    k, d, _ = A_target.shape
    vg = _inv_core(k, d, _V._SPR_CAP)
    At = jnp.asarray(A_target, jnp.float64)
    r = minimize_lbfgs_mt(lambda M: vg(M, At)[0], jnp.zeros(k * d * d, dtype=jnp.float64),
                          maxiter=maxiter, maxcor=maxcor)
    return np.asarray(r.x).reshape(k, d, d), float(np.sqrt(2.0 * float(r.fun)))


# ------------------------------------------------------------------ Hannan-Rissanen ---- #
def hr_factors(Z, p, q, P=0, Q=0, s=0, X=None, sx=0, h=None, ridge_rel=1e-6):
    """Two-stage LS factor estimates (Phi, Phi_s, Theta, Theta_s, B) -- see module docstring."""
    Z = np.asarray(Z, float); T, d = Z.shape
    X = None if (X is None or sx == 0) else np.asarray(X, float)
    d_x = 0 if X is None else X.shape[1]
    lag_max = max(p, q, s * max(P, Q), 1)
    if h is None:                                            # long-AR order: > model memory, << T
        h = int(min(max(10, 2 * lag_max, int(np.ceil(2.0 * np.log(max(T, 3)) ** 2))),
                    max(5, (T - 10) // max(4 * d, 1))))
    h = max(1, min(h, T // 3))
    Zc = Z - Z.mean(0)

    def _ls(Y, cols):                                        # ridge LS, returns (sum_cols, d)
        Xm = np.concatenate(cols, axis=1)
        G = Xm.T @ Xm
        lam = ridge_rel * max(np.trace(G) / max(G.shape[0], 1), 1e-12)
        return np.linalg.solve(G + lam * np.eye(G.shape[0]), Xm.T @ Y)

    # ---- stage 1: long VAR(h) (+ exo) -> innovation proxies -------------------------- #
    cols1 = [Zc[h - i:T - i] for i in range(1, h + 1)]
    if d_x > 0:
        cols1 += [X[h - i:T - i] for i in range(0, sx)]
    B1 = _ls(Zc[h:], cols1)
    A_res = np.vstack([np.zeros((h, d)), Zc[h:] - np.concatenate(cols1, axis=1) @ B1])

    # ---- stage 2: multiplicative main-effect blocks ---------------------------------- #
    k0 = max(h + max(q, s * Q), lag_max) + 1
    if k0 >= T - 5:                                          # not enough data -> zeros pilot
        return (np.zeros((p, d, d)), np.zeros((P, d, d)), np.zeros((q, d, d)),
                np.zeros((Q, d, d)), np.zeros((sx, d, d_x)), dict(ok=False, h=h))
    Y2 = Zc[k0:]
    seas = lambda K: ([s * k for k in range(1, K + 1)] if (K > 0 and s > 0) else [])
    blocks, sizes = [], []
    for L, src in ((list(range(1, p + 1)), Zc), (seas(P), Zc),
                   (list(range(1, q + 1)), A_res), (seas(Q), A_res)):
        blocks += [src[k0 - l:T - l] for l in L]; sizes.append(len(L))
    if d_x > 0:
        blocks += [X[k0 - l:T - l] for l in range(0, sx)]; sizes.append(sx)
    else:
        sizes.append(0)
    B2 = _ls(Y2, blocks)
    off = 0

    def _take(n, width, sign):
        nonlocal off
        out = np.stack([sign * B2[(off + i) * width:(off + i + 1) * width].T for i in range(n)]) \
            if n > 0 else np.zeros((0, d, width))
        off += n
        return out
    Phi = _take(sizes[0], d, 1.0); Phi_s = _take(sizes[1], d, 1.0)
    Theta = _take(sizes[2], d, -1.0); Theta_s = _take(sizes[3], d, -1.0)
    B = _take(sizes[4], d_x, 1.0) if d_x > 0 else np.zeros((sx, d, 0))
    return (Phi.reshape(p, d, d), Phi_s.reshape(P, d, d), Theta.reshape(q, d, d),
            Theta_s.reshape(Q, d, d), B.reshape(sx, d, d_x), dict(ok=True, h=h))


def pilot_state(Z, p, q, P=0, Q=0, s=0, sx=0, X=None, pin_lag1=True, phi1_var=4.0,
                th1_var=4.0, rho_max=None, verbose=False):
    """HR pilot packed into the flat `_sx_*` state (Dn,).  rho_max defaults to 1-1/sqrt(T).
    Returns (x0, info); on any failure returns zeros (the previous default) with info['ok']=False."""
    Z = np.asarray(Z, float); T, d = Z.shape
    d_x = 0 if (X is None or sx == 0) else int(np.asarray(X).shape[1])
    _, Dn, _ = _sx_groups(p, q, P, Q, sx, d, d_x, pin_lag1, phi1_var, th1_var)
    from . import core as _V
    rho = (1.0 - 1.0 / np.sqrt(max(T, 4))) if rho_max is None else float(rho_max)
    if _V._SPR_CAP is not None:                              # target must lie inside the capped image
        rho = min(rho, 0.995 * float(_V._SPR_CAP))
    info = dict(ok=False, rho_max=rho, T=int(T))
    try:
        Phi, Phi_s, Theta, Theta_s, B, hi = hr_factors(Z, p, q, P, Q, s, X, sx)
        info.update(hi)
        if not hi['ok']:
            return np.zeros(Dn), info
        packed, resid, sprs = [], 0.0, {}
        for nm, st in (('phi', Phi), ('phi_s', Phi_s), ('theta', Theta), ('theta_s', Theta_s)):
            st_c, spr_c, c = clamp_stack(st, rho)
            sprs[nm] = (companion_spr(st), spr_c, c)
            M, r = invert_par_to_M(st_c)
            packed.append(np.asarray(M).ravel()); resid = max(resid, r)
        x0 = np.concatenate([packed[0], packed[1], packed[2], packed[3],
                             np.asarray(B, float).ravel()])
        assert x0.size == Dn, f"pilot state {x0.size} != Dn {Dn}"
        if not np.all(np.isfinite(x0)):
            return np.zeros(Dn), info
        info.update(ok=True, par_resid=float(resid), spr=sprs,
                    clamped=any(v[2] < 1.0 for v in sprs.values()))
        if verbose:
            print(f"    [hr pilot] T={T} rho_max={rho:.4f} par_resid={resid:.2e} "
                  f"spr={ {k: round(v[0], 3) for k, v in sprs.items()} } "
                  f"clamped={info['clamped']}", flush=True)
        return x0, info
    except Exception as e:                                   # never let the pilot break a fit
        info['err'] = repr(e)
        return np.zeros(Dn), info


def pilot_x0(Z, p, q, P=0, Q=0, s=0, sx=0, X=None, mode=None, pin_lag1=True,
             phi1_var=4.0, th1_var=4.0, verbose=False):
    """The drop-in `x0` for grid_cv.grid_select / _sx_map_core: HR pilot in PAR coordinates,
    or None (= zeros start) when disabled or when the pilot fails.  MODE selects which factors
    the pilot supplies ('phi' default, 'full', 'off') -- see the module header."""
    md = (MODE if mode is None else mode)
    if md == 'off':
        return None
    Z = np.asarray(Z, float); d = Z.shape[1]
    d_x = 0 if (X is None or sx == 0) else int(np.asarray(X).shape[1])
    x0, info = pilot_state(Z, p, q, P, Q, s, sx, X, pin_lag1, phi1_var, th1_var, verbose=verbose)
    if not info.get('ok'):
        return None
    if md == 'phi':                                          # zero the MA segments (2 and 3)
        o = np.cumsum([0, p * d * d, P * d * d, q * d * d, Q * d * d, sx * d * d_x])
        x0 = np.asarray(x0, float).copy(); x0[o[2]:o[4]] = 0.0
    # The pilot is built in PAR (theta) coordinates, but the optimizer state is the unconstrained
    # psi with theta = sigma_B(psi) (varmax K_B squash).  Map through the exact inverse so the
    # optimizer STARTS at the pilot's PAR point rather than at a ~0.99-shrunk copy of it.  A pilot
    # outside K_B (not observed in practice) falls back to the zeros start.
    from . import core as _V
    try:
        return _V.kb_unsquash(x0)
    except AssertionError:
        return None
