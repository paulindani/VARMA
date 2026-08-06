"""
VARMAX(p, q, s) estimation and prediction.

Model:
  y_t = Σ_j Φ_j y_{t-j} + Σ_j Θ_j a_{t-j} + Σ_j B_j x_{t-j} + a_t

where:
  y_t: (d_y,) endogenous variables
  x_t: (d_x,) exogenous variables
  a_t ~ N(0, Σ)  with Σ being d_y × d_y
  Φ_j: (d_y, d_y) AR coefficients, j=1,...,p
  Θ_j: (d_y, d_y) MA coefficients, j=1,...,q
  B_j: (d_y, d_x) exogenous coefficients, j=1,...,s

The model is rewritten as a VAR(m) approximation:
  y_t = Σ_j Π_j^{yy} y_{t-j} + Σ_j Π_j^{yx} x_{t-j} + a_t

where Π^{yy}_{1:m} follows the VARMA recursion from (Φ, Θ),
and Π^{yx}_{1:m} follows a related recursion from (B, Θ).

Sufficient statistics are precomputed once (O(T)) and all subsequent
loss/gradient evaluations are O(m² d² + d³), independent of T.

Stationarity and invertibility are enforced *by construction* via the
partial-autocorrelation reparametrisation (PAR; Ansley-Kohn / Heaps): the
free parameters are unconstrained matrices (M_Φ, M_Θ) that map through the
smooth bijection `_par_map` onto the strictly stable/invertible set, so no
projection or constraint step is needed during optimisation or sampling.

The RLS / JMAP MAP fits are in `seasonal_varmax_map`; sigma selection is in grid_cv.grid_select.
"""
from __future__ import annotations

import functools
import os

import jax
# Float32 by default. The Parseval approach works well in float32.
# Callers can set jax.config.update("jax_enable_x64", True) if needed.
import jax.numpy as jnp
import numpy as np


# ============================================================
# Numerically stable log-det with custom VJP
# ============================================================

@jax.custom_vjp
def stable_log_det_pd(A):
    """log|A| for symmetric positive-definite A, with a custom VJP that
    computes the gradient as A^{-1} via Cholesky solve — avoiding the
    autodiff backward pass through cholesky → log → sum which accumulates
    fp32 rounding errors.

    Forward: standard Cholesky log-det (same as jnp.linalg.slogdet).
    Backward: grad = A^{-1} (analytical formula for d log|A| / dA).
    """
    L = jnp.linalg.cholesky(A)
    return 2.0 * jnp.sum(jnp.log(jnp.diag(L)))


def _stable_log_det_fwd(A):
    L = jnp.linalg.cholesky(A)
    log_det = 2.0 * jnp.sum(jnp.log(jnp.diag(L)))
    return log_det, L  # save L for backward


def _stable_log_det_bwd(L, g):
    # d log|A| / dA = A^{-1} = L^{-T} L^{-1}
    # For symmetric A, the gradient is A^{-1} (symmetrized for the VJP).
    eye = jnp.eye(L.shape[0])
    Linv = jax.scipy.linalg.solve_triangular(L, eye, lower=True)
    Ainv = Linv.T @ Linv
    # VJP: multiply by the incoming scalar gradient g, and symmetrize
    # (since A is symmetric, only the symmetric part of the cotangent matters)
    return (g * (Ainv + Ainv.T) / 2.0,)


stable_log_det_pd.defvjp(_stable_log_det_fwd, _stable_log_det_bwd)


# ============================================================
# Sufficient statistics for VARMAX
# ============================================================





# ============================================================
# Raw sufficient-stats bundle (supports online per-window standardization)
# ============================================================
#
# For rolling-window fits where each window uses its OWN (mu, sigma)
# standardization, the sufficient stats on Z = (Y - mu)/sig cannot be
# updated online directly (because mu/sigma change between windows).
#
# Workaround: maintain RAW sufficient statistics (on unnormalized Y)
# together with first-moment vectors M_target, M_lag_y and the scalar
# first/second moments of Y over the full training window. These can
# all be updated online with the same slab-wise add/remove pattern as
# `update_sufficient_stats_varmax`. At fit time, convert to normalized
# stats via a closed-form linear correction given the current mu/sig.
#
# Currently d_x=0 is supported in `normalize_stats_bundle_varmax`.
# The raw-bundle compute/update helpers handle d_x>0 already, so adding
# exogenous support is just a matter of extending the normalize helper.







# ============================================================
# Pi recursion for VARMAX
# ============================================================

def compute_Pi_yy_from_phi(Phi_1p, Theta_1q, m, n_fft=None):
    """Pi_1..Pi_m of the VARMA AR(inf) formed DIRECTLY from the expanded (Phi, Theta) -- no lax.scan
    and no B-correction.  The Box-Jenkins seed of compute_Pi_yy_spectral is exactly B(z) = -I + Phi(z)
    (since Pi_j - sum_k Theta_k Pi_{j-k} = Phi_j by the recursion), so
        Pi(z) = (I - Theta(z))^{-1} (-I + Phi(z))
    is obtained from Phi alone.  This skips BOTH the O(p*q d^3) recursion (_pi_from_phi_theta_scan)
    AND the O(p*q d^3) correction inside compute_Pi_yy_spectral; only the FFT inversion remains.
    Numerically identical to compute_Pi_yy_spectral(_pi_from_phi_theta_scan(Phi,Theta), Theta, m).
    Cost: O(n_fft d^2 log n_fft + n_fft d^3); reverse-mode stores no scan intermediates."""
    p, d, _ = Phi_1p.shape
    q = Theta_1q.shape[0]
    if q == 0:                                                        # pure VAR: Pi = Phi, no MA inversion / no FFT
        if m <= p:
            return Phi_1p[:m]
        return jnp.concatenate([Phi_1p, jnp.zeros((m - p, d, d), Phi_1p.dtype)], axis=0)
    if n_fft is None:
        n_fft = 1
        while n_fft < 2 * m:
            n_fft *= 2
    I = jnp.eye(d, dtype=Phi_1p.dtype)
    B_mat = jnp.concatenate([(-I)[None], Phi_1p], axis=0)              # B(z) = -I + Phi(z), the AR seed
    Theta_pad = jnp.zeros((n_fft, d, d), dtype=Phi_1p.dtype).at[1:q + 1].set(Theta_1q)
    Theta_fft = jnp.fft.rfft(Theta_pad, axis=0)
    n_freq = Theta_fft.shape[0]
    I_freq = jnp.broadcast_to(I.astype(Theta_fft.dtype), (n_freq, d, d))
    B_fft = jnp.fft.rfft(B_mat, n=n_fft, axis=0)
    A_fft = jnp.linalg.solve(I_freq - Theta_fft, B_fft)
    return jnp.fft.irfft(A_fft, n=n_fft, axis=0)[1:m + 1]             # Pi_1..Pi_m


def compute_Pi_yx_all(B_1s, Theta_1q, Pi_yy_all, m, s):
    """
    Compute Pi^{yx}_{1:m} from (B_{1:s}, Theta_{1:q}, Pi^{yy}_{1:m}).

    The recursion is:
      Pi^{yx}_j = B_j + Σ_k Θ_k Pi^{yx}_{j-k}  for j > 0
    where B_j = 0 for j > s, and Pi^{yx}_0 = 0.

    This follows from the VARMAX innovation recursion:
      a_t = y_t - Σ_j Pi^{yy}_j y_{t-j} - Σ_j Pi^{yx}_j x_{t-j}
    and the MA part Θ_k a_{t-k} affecting future innovations.
    """
    d_y, d_x = B_1s.shape[1], B_1s.shape[2]
    q = Theta_1q.shape[0]

    if q == 0:
        # No MA: Pi^{yx}_j = B_j for j <= s, 0 otherwise
        if m <= s:
            return B_1s[:m]
        zeros = jnp.zeros((m - s, d_y, d_x))
        return jnp.concatenate([B_1s, zeros], axis=0)

    # Pi^{yx}_{-q+1}, ..., Pi^{yx}_0, Pi^{yx}_1, ..., Pi^{yx}_s
    Pi_yx_ext = jnp.zeros((q + s, d_y, d_x))
    # Pi^{yx}_0 = 0 is at index q-1
    # Pi^{yx}_j = B_j for j=1,...,s at indices q, q+1, ..., q+s-1
    Pi_yx_ext = Pi_yx_ext.at[q:q + s].set(B_1s)

    # But we also need to account for Θ_k @ Pi^{yx}_{j-k} in the recursion
    # For j=1: Pi^{yx}_1 = B_1 + Σ_k Θ_k @ Pi^{yx}_{1-k}
    # Pi^{yx}_{1-k} for k=1,...,q: Pi^{yx}_0, Pi^{yx}_{-1}, ..., Pi^{yx}_{1-q}
    # All zero! So Pi^{yx}_1 = B_1. Same for j <= min(s, q): recursion only adds zeros.
    # Actually no — for j=2: Pi^{yx}_2 = B_2 + Θ_1 @ Pi^{yx}_1 + Θ_2 @ Pi^{yx}_0
    # = B_2 + Θ_1 @ B_1

    # Let me use a scan approach similar to Pi_yy
    # Initialize history: [Pi^{yx}_{-q+1}, ..., Pi^{yx}_0] = all zeros.
    # {V:chains} mantle: seed from the per-chain B_1s/Theta_1q so the scan carry's varying-axis (vma) tag
    # matches the body's output under shard_map (the body adds B_j + Theta@history, both chain-varying).
    # Outside shard_map this is a numerical no-op (adds 0).  Mirrors compute_Pi_yy_from_phi's M_stack mantle.
    history_init = jnp.zeros((q, d_y, d_x)) + 0.0 * (jnp.sum(B_1s) + jnp.sum(Theta_1q))

    # For j=1,...,m: Pi^{yx}_j = B_j + Σ_k Θ_k @ history[k-1]
    # where history[k-1] = Pi^{yx}_{j-k} for k=1,...,q

    # Pad B to length m (B_j = 0 for j > s)
    B_padded = jnp.zeros((m, d_y, d_x))
    B_padded = B_padded.at[:s].set(B_1s)

    def step_yx(history, B_j):
        # Pi^{yx}_j = B_j + Σ_k Θ_k @ history[k]
        # history[0] = Pi^{yx}_{j-1}, history[1] = Pi^{yx}_{j-2}, etc.
        ma_term = jnp.einsum('kab,kbc->ac', Theta_1q, history)
        Pi_yx_j = B_j + ma_term
        new_history = jnp.roll(history, 1, axis=0).at[0].set(Pi_yx_j)
        return new_history, Pi_yx_j

    _, Pi_yx_all = jax.lax.scan(step_yx, history_init, B_padded)
    return Pi_yx_all  # (m, d_y, d_x)


# ============================================================
# Parseval approach: O(m d_y^2 log m) per iteration (d_x=0)
# ============================================================


def _toeplitz_quadratic(Pi, C):
    """Compute Toeplitz quadratic form via FFT convolution.

    sum_{k,l=0}^{m-1} Pi[k] @ C[(k-l) mod n_block] @ Pi[l]^T

    Pi : (m, d_row, d_col), C : (m, d_col, d_col)
    Returns : (d_row, d_row)

    Computed in two steps:
      1. H[i] = sum_j C[(i-j)] @ Pi[j]^T   (Toeplitz matvec via FFT)
      2. PS2 = sum_i Pi[i] @ H[i]           (plain dot product)

    Cost: O(m * d_col^2 * log(m)).
    """
    m = Pi.shape[0]
    d_col = C.shape[1]

    n_fft = 1
    while n_fft < 2 * m:
        n_fft *= 2

    C_full = jnp.zeros((n_fft, d_col, d_col))
    C_full = C_full.at[:m].set(C)
    if m > 1:
        C_full = C_full.at[n_fft - m + 1:].set(
            C[1:][::-1].transpose(0, 2, 1))

    C_fft = jnp.fft.rfft(C_full, axis=0)
    Pi_fft = jnp.fft.rfft(Pi, n=n_fft, axis=0)

    H_fft = jnp.einsum('fcd,fbd->fcb', C_fft, Pi_fft)
    H = jnp.fft.irfft(H_fft, n=n_fft, axis=0)

    # Reshape to single matmul: (pd, m*d) @ (m*d, pd) = (pd, pd)
    m_val = Pi.shape[0]
    d_row = Pi.shape[1]
    d_col = Pi.shape[2]
    Pi_flat = Pi.transpose(1, 0, 2).reshape(d_row, m_val * d_col)
    H_flat = H[:m_val].reshape(m_val * d_col, d_row)
    return Pi_flat @ H_flat


def _toeplitz_cross_quadratic(Pi_left, Pi_right, C_pos, C_neg):
    """Cross-quadratic form: pi_left^T @ Toeplitz(C) @ pi_right.

    Pi_left : (m, d_row_l, d_col_l)
    Pi_right : (m, d_row_r, d_col_r)
    C_pos : (m, d_col_l, d_col_r) — blocks for non-negative lag differences
    C_neg : (m-1, d_col_l, d_col_r) — blocks for negative lag differences

    The block Toeplitz matrix has:
      T[i,j] = C_pos[i-j]  for i >= j
      T[i,j] = C_neg[j-i-1]  for i < j

    Note: for the symmetric case (S_2_yy), C_neg[k] = C_pos[k+1]^T, but for
    the cross case (S_2_yx), they are independent.

    Returns (d_row_l, d_row_r).

    Cost: O(m * d_col_l * d_col_r * log m).
    """
    m = Pi_left.shape[0]
    d_col_l = C_pos.shape[1]
    d_col_r = C_pos.shape[2]

    n_fft = 1
    while n_fft < 2 * m:
        n_fft *= 2

    # Build the full kernel: C_full[0..m-1] = C_pos, C_full[n_fft-m+1..n_fft-1] = C_neg (reversed)
    # All blocks have the same shape (d_col_l, d_col_r).
    C_full = jnp.zeros((n_fft, d_col_l, d_col_r))
    C_full = C_full.at[:m].set(C_pos)
    if m > 1:
        C_full = C_full.at[n_fft - m + 1:].set(C_neg[::-1])

    C_fft = jnp.fft.rfft(C_full, axis=0)
    Pi_right_fft = jnp.fft.rfft(Pi_right, n=n_fft, axis=0)

    # H[i, c, b] = sum_j C_full[(i-j) mod n_fft, c, d] * Pi_right[j, b, d]
    H_fft = jnp.einsum('fcd,fbd->fcb', C_fft, Pi_right_fft)
    H = jnp.fft.irfft(H_fft, n=n_fft, axis=0)

    return jnp.einsum('iac,icb->ab', Pi_left, H[:m])


def _parseval_short_conv(Pi_yy, Y_seg):
    """Short convolution of Pi (m, d_y, d_y) with Y_seg (L, d_y).

    Returns conv[0:L, d_y] = first L values of linear convolution.
    Used for the head boundary correction.
    """
    m_val = Pi_yy.shape[0]
    L = Y_seg.shape[0]
    n = 1
    while n < m_val + L:
        n *= 2
    Pf = jnp.fft.rfft(Pi_yy, n=n, axis=0)
    Yf = jnp.fft.rfft(Y_seg, n=n, axis=0)
    return jnp.fft.irfft(jnp.einsum('fab,fb->fa', Pf, Yf), n=n, axis=0)[:L]


def _parseval_tail_conv(Pi_yy, Y_tail):
    """Cross-correlation of Pi with reversed Y_tail for tail boundary correction.

    Computes conv[T-1+n'] = sum_{k=n'}^{m-1} Pi[k] * Y[T-1+n'-k] for n'=0..m-1,
    using only Y_tail = Y[T-m:T].

    Returns (m, d_y).
    """
    m_val = Pi_yy.shape[0]
    Y_rev = Y_tail[::-1]
    n = 1
    while n < 2 * m_val:
        n *= 2
    Pf = jnp.fft.rfft(Pi_yy, n=n, axis=0)
    Yrf = jnp.fft.rfft(Y_rev, n=n, axis=0)
    return jnp.fft.irfft(
        jnp.einsum('fb,fab->fa', Yrf.conj(), Pf), n=n, axis=0)[:m_val]


def _prepass_block_len(m):
    """Block transform length for the blocked pre-pass: power of two >= 4m."""
    n_b = 1
    while n_b < 4 * m:
        n_b *= 2
    return n_b


@functools.partial(jax.jit, static_argnums=(1, 2, 3))
def _parseval_blocked_slab(A, T, m, n_b):
    """Blocked (overlap-save) FFT correlation over all channel pairs of A: returns the
    slab D[l, i, j] = sum_t A[t, i] * A[t + l - (m-1), j] for l = 0..2m-2, i.e. the
    zero-padded linear lagged cross-products at lags -(m-1)..m-1.

    Anchor blocks of length H = n_b - 2m + 2 tile [0, T); each pairs with the shifted
    length-n_b segment starting m-1 rows earlier, so the circular correlation is
    alias-free on the kept lags (H - 1 + 2m - 2 = n_b - 1). All blocks share two batched
    forward transforms, the per-block cross-spectra accumulate in a single einsum, and
    one length-n_b inverse transform per channel pair recovers the slab.

    Cost with d = A.shape[1] channels: O(T log m * d) forward transforms +
    O(T * d^2) spectrum accumulation + O(m log m * d^2) inverse transforms,
    so O(T log m * d^2) in total (versus O(T m d^2) direct summation).
    """
    d = A.shape[1]
    H = n_b - 2 * m + 2
    k = -(-T // H)
    Ap = jnp.concatenate([
        jnp.zeros((m - 1, d), A.dtype), A,
        jnp.zeros((k * H + n_b - (m - 1) - T, d), A.dtype)], axis=0)
    s = jnp.arange(k)[:, None] * H
    F_anc = jnp.fft.rfft(Ap[s + (m - 1) + jnp.arange(H)[None, :]], n=n_b, axis=1)
    F_shf = jnp.fft.rfft(Ap[s + jnp.arange(n_b)[None, :]], axis=1)
    G = jnp.einsum('kfi,kfj->fij', F_anc.conj(), F_shf)
    return jnp.fft.irfft(G, n=n_b, axis=0)[:2 * m - 1]


def compute_parseval_precompute(Y_train, m, X_train=None):
    """Precompute quantities for the Parseval approach (once per window).

    Computes circular autocovariance blocks and boundary segments for
    the Parseval + boundary correction approach to R computation.

    For d_x=0 (X_train is None): returns yy quantities only.
    For d_x>0: also returns xx and yx cross quantities.

    Cost: O(T log m * (d_y + d_x)^2) via blocked (overlap-save) FFT correlation,
    see _parseval_blocked_slab. The slab holds all channel pairs at lags
    -(m-1)..m-1, so every returned covariance block is a slice of it.

    Parameters
    ----------
    Y_train : (T, d_y) — standardized training data
    m : int — truncation parameter
    X_train : (T, d_x) or None — exogenous data (not standardized)

    Returns
    -------
    dict with keys:
        'C_T_yy' : (m, d_y, d_y), 'Y_head' : (m-1, d_y), 'Y_tail' : (m, d_y)
        and when d_x > 0:
        'C_T_xx' : (m, d_x, d_x), 'X_head' : (m-1, d_x), 'X_tail' : (m, d_x)
        'C_yx_pos' : (m, d_y, d_x), 'C_yx_neg' : (m-1, d_y, d_x) — cross-cov at ±lags
    """
    T, d_y = Y_train.shape
    has_x = X_train is not None and X_train.shape[1] > 0
    A = jnp.concatenate([Y_train, X_train], axis=1) if has_x else jnp.asarray(Y_train)
    D = _parseval_blocked_slab(A, int(T), int(m), _prepass_block_len(m))
    D_pos = D[m - 1:]        # lags 0..m-1: D_pos[tau, i, j] = sum_t A[t,i] A[t+tau,j]

    result = {
        'C_T_yy': D_pos[:, :d_y, :d_y],    # = sum_t Y[t,a] Y[t+tau,b] = C_yy[tau].T
        'Y_head': Y_train[:m - 1],
        'Y_tail': Y_train[T - m:],
        'T': T,
    }

    if has_x:
        result['C_T_xx'] = D_pos[:, d_y:, d_y:]
        # C_yx[tau, a, b] = sum_t Y[t, a] * X[t+tau, b]; negative lags reversed so that
        # C_yx_neg[j] is lag -(j+1), matching compute_R_varmax_parseval's convention.
        result['C_yx_pos'] = D_pos[:, :d_y, d_y:]
        result['C_yx_neg'] = D[:m - 1, :d_y, d_y:][::-1]
        result['X_head'] = X_train[:m - 1]
        result['X_tail'] = X_train[T - m:]

    return result


# ============================================================
# Online Parseval bundle: O(shift * m * d_y^2) per window update
# ============================================================

def compute_parseval_bundle(Y_train, m, X_train=None):
    """Compute initial Parseval bundle from raw training data.

    Stores raw autocovariance R_raw[τ], partial sums S_right, S_left,
    moments, and boundary values — all needed to derive Parseval
    precomputed quantities for any (mu, sig) standardization.

    Supports both d_x=0 (pure VARMA) and d_x>0 (VARMAX).

    Cost: O(T log m * (d_y + d_x)^2) initially (blocked FFT pre-pass).
    Subsequent windows use update_parseval_bundle at O(shift * m * (d_y^2 + d_x^2)).

    Parameters
    ----------
    Y_train : (T, d_y) — raw (un-standardized) training data
    m : int
    X_train : (T, d_x) or None — exogenous data (not standardized)

    Returns
    -------
    bundle : dict
    """
    T, d_y = Y_train.shape
    d_x = X_train.shape[1] if X_train is not None else 0
    N = T - m

    # S_0, S_1_yy
    targets = Y_train[m:]
    S_0 = targets.T @ targets
    indices = jnp.arange(N)[None, :] + (m - 1 - jnp.arange(m))[:, None]
    lag_y = Y_train[indices]
    S_1_yy = jnp.einsum('jta,tb->jab', lag_y, targets)
    M_target = targets.sum(axis=0)
    M_lag_y = lag_y.sum(axis=1)

    # Running moments for per-window (mu, sig)
    total_sum_y = Y_train.sum(axis=0)
    total_sq_y = (Y_train * Y_train).sum(axis=0)

    # Raw lagged cross-products via the blocked FFT pre-pass (all channel pairs at once)
    A = jnp.concatenate([Y_train, X_train], axis=1) if d_x > 0 else jnp.asarray(Y_train)
    D_slab = _parseval_blocked_slab(A, int(T), int(m), _prepass_block_len(m))
    D_pos = D_slab[m - 1:]
    R_raw_yy = D_pos[:, :d_y, :d_y]

    # S_right_y, S_left_y
    cumsum_Y = jnp.cumsum(Y_train, axis=0)
    total_Y = cumsum_Y[-1]
    S_right_y = cumsum_Y[T - 1 - jnp.arange(m)]
    cumsum_Y_shifted = jnp.concatenate([jnp.zeros((1, d_y)), cumsum_Y[:m - 1]], axis=0)
    S_left_y = total_Y[None, :] - cumsum_Y_shifted

    # Boundary
    Y_head_raw = Y_train[:m - 1]
    Y_tail_raw = Y_train[T - m:]

    bundle = {
        'S_0': S_0, 'S_1_yy': S_1_yy,
        'M_target': M_target, 'M_lag_y': M_lag_y,
        'total_sum_y': total_sum_y, 'total_sq_y': total_sq_y,
        'R_raw_yy': R_raw_yy, 'S_right_y': S_right_y, 'S_left_y': S_left_y,
        'Y_head_raw': Y_head_raw, 'Y_tail_raw': Y_tail_raw,
        'T': T, 'N': N, 'm': m, 'd_y': d_y, 'd_x': d_x,
    }

    # Backward compat: alias for d_x=0 code
    bundle['S_1'] = S_1_yy
    bundle['R_raw'] = R_raw_yy
    bundle['S_right'] = S_right_y
    bundle['S_left'] = S_left_y

    if d_x > 0:
        lag_x = X_train[indices]
        S_1_xy = jnp.einsum('jta,tb->jab', lag_x, targets)
        M_lag_x = lag_x.sum(axis=1)

        R_raw_xx = D_pos[:, d_y:, d_y:]

        # S_right_x, S_left_x
        cumsum_X = jnp.cumsum(X_train, axis=0)
        total_X = cumsum_X[-1]
        S_right_x = cumsum_X[T - 1 - jnp.arange(m)]
        cumsum_X_shifted = jnp.concatenate([jnp.zeros((1, d_x)), cumsum_X[:m - 1]], axis=0)
        S_left_x = total_X[None, :] - cumsum_X_shifted

        # R_raw_yx[tau, a, b] = sum_t Y[t,a]*X[t+tau,b]; negative lags reversed so that
        # R_raw_yx_neg[j] is lag -(j+1)
        R_raw_yx_pos = D_pos[:, :d_y, d_y:]
        R_raw_yx_neg = D_slab[:m - 1, :d_y, d_y:][::-1]

        # S_left_x_for_yx[τ] = sum_{t=τ}^{T-1} X[t, b] (for yx normalization)
        # S_right_y_for_yx already = S_right_y (reuse)

        # Boundary X
        X_head_raw = X_train[:m - 1]
        X_tail_raw = X_train[T - m:]

        bundle.update({
            'S_1_xy': S_1_xy, 'M_lag_x': M_lag_x,
            'R_raw_xx': R_raw_xx,
            'S_right_x': S_right_x, 'S_left_x': S_left_x,
            'R_raw_yx_pos': R_raw_yx_pos, 'R_raw_yx_neg': R_raw_yx_neg,
            'X_head_raw': X_head_raw, 'X_tail_raw': X_tail_raw,
        })

    return bundle


def update_parseval_bundle(bundle_prev, Y_union, shift, m, X_union=None):
    """Update Parseval bundle when the window shifts by `shift` rows.

    Y_union has shape (T + shift, d_y), covering the union of old and new
    windows.  All updates are O(shift * m * (d_y^2 + d_x^2 + d_y*d_x)),
    independent of T.

    Parameters
    ----------
    bundle_prev : dict from compute_parseval_bundle or previous update
    Y_union : (T + shift, d_y)
    shift : int
    m : int
    X_union : (T + shift, d_x) or None — exogenous union (if d_x > 0)
    """
    T = bundle_prev['T']
    d_y = bundle_prev['d_y']
    d_x = bundle_prev['d_x']

    # --- Common index arrays ---
    rem_targets = Y_union[m:m + shift]
    add_targets = Y_union[T:T + shift]
    idx_rem = (m - 1 - jnp.arange(m))[:, None] + jnp.arange(shift)[None, :]
    idx_add = (T - 1 - jnp.arange(m))[:, None] + jnp.arange(shift)[None, :]

    rem_lags_y = Y_union[idx_rem]   # (m, shift, d_y)
    add_lags_y = Y_union[idx_add]   # (m, shift, d_y)

    rem_left_y = Y_union[:shift]                                 # (shift, d_y)
    rem_right_idx = jnp.arange(m)[:, None] + jnp.arange(shift)[None, :]
    rem_right_y = Y_union[rem_right_idx]                         # (m, shift, d_y)
    add_right_y = Y_union[T:T + shift]                           # (shift, d_y)
    add_left_idx = (T - jnp.arange(m))[:, None] + jnp.arange(shift)[None, :]
    add_left_y = Y_union[add_left_idx]                           # (m, shift, d_y)

    # --- S_0, S_1_yy ---
    S_0_new = bundle_prev['S_0'] + add_targets.T @ add_targets - rem_targets.T @ rem_targets
    S_1_yy_new = (bundle_prev['S_1_yy']
                  + jnp.einsum('jta,tb->jab', add_lags_y, add_targets)
                  - jnp.einsum('jta,tb->jab', rem_lags_y, rem_targets))
    M_target_new = bundle_prev['M_target'] - rem_targets.sum(0) + add_targets.sum(0)
    M_lag_y_new = bundle_prev['M_lag_y'] - rem_lags_y.sum(1) + add_lags_y.sum(1)

    # --- Running moments ---
    rem_block_y = Y_union[:shift]
    add_block_y = Y_union[T:T + shift]
    total_sum_new = bundle_prev['total_sum_y'] - rem_block_y.sum(0) + add_block_y.sum(0)
    total_sq_new = (bundle_prev['total_sq_y']
                    - (rem_block_y * rem_block_y).sum(0)
                    + (add_block_y * add_block_y).sum(0))

    # --- R_raw_yy update ---
    dR_yy_add = jnp.einsum('mta,tb->mab', add_left_y, add_right_y)
    dR_yy_rem = jnp.einsum('ta,mtb->mab', rem_left_y, rem_right_y)
    R_raw_yy_new = bundle_prev['R_raw_yy'] + dR_yy_add - dR_yy_rem

    # --- S_right_y, S_left_y ---
    rem_sum_y = rem_left_y.sum(0)
    S_right_y_new = bundle_prev['S_right_y'] + add_left_y.sum(1) - rem_sum_y[None, :]
    add_sum_y = add_right_y.sum(0)
    S_left_y_new = bundle_prev['S_left_y'] + add_sum_y[None, :] - rem_right_y.sum(1)

    # --- Boundary raw Y ---
    Y_head_raw_new = Y_union[shift:shift + m - 1]
    Y_tail_raw_new = Y_union[T + shift - m:T + shift]

    result = {
        'S_0': S_0_new, 'S_1_yy': S_1_yy_new,
        'M_target': M_target_new, 'M_lag_y': M_lag_y_new,
        'total_sum_y': total_sum_new, 'total_sq_y': total_sq_new,
        'R_raw_yy': R_raw_yy_new, 'S_right_y': S_right_y_new, 'S_left_y': S_left_y_new,
        'Y_head_raw': Y_head_raw_new, 'Y_tail_raw': Y_tail_raw_new,
        'T': T, 'N': T - m, 'm': m, 'd_y': d_y, 'd_x': d_x,
        # Backward compat aliases
        'S_1': S_1_yy_new, 'R_raw': R_raw_yy_new,
        'S_right': S_right_y_new, 'S_left': S_left_y_new,
    }

    if d_x > 0 and X_union is not None:
        rem_lags_x = X_union[idx_rem]    # (m, shift, d_x)
        add_lags_x = X_union[idx_add]    # (m, shift, d_x)
        rem_left_x = X_union[:shift]
        rem_right_x = X_union[rem_right_idx]
        add_right_x = X_union[T:T + shift]
        add_left_x = X_union[add_left_idx]

        # S_1_xy
        S_1_xy_new = (bundle_prev['S_1_xy']
                      + jnp.einsum('jta,tb->jab', add_lags_x, add_targets)
                      - jnp.einsum('jta,tb->jab', rem_lags_x, rem_targets))
        M_lag_x_new = bundle_prev['M_lag_x'] - rem_lags_x.sum(1) + add_lags_x.sum(1)

        # R_raw_xx
        dR_xx_add = jnp.einsum('mta,tb->mab', add_left_x, add_right_x)
        dR_xx_rem = jnp.einsum('ta,mtb->mab', rem_left_x, rem_right_x)
        R_raw_xx_new = bundle_prev['R_raw_xx'] + dR_xx_add - dR_xx_rem

        # S_right_x, S_left_x
        S_right_x_new = bundle_prev['S_right_x'] + add_left_x.sum(1) - rem_left_x.sum(0)[None, :]
        S_left_x_new = bundle_prev['S_left_x'] + add_right_x.sum(0)[None, :] - rem_right_x.sum(1)

        # R_raw_yx: C_yx[τ, a, b] = sum_t Y[t,a]*X[t+τ,b]
        # Positive lags: dR_yx_pos[τ] = add_left_y[τ] @ add_right_x^T - rem_left_y @ rem_right_x[τ]^T
        dR_yx_pos_add = jnp.einsum('mta,tb->mab', add_left_y, add_right_x)
        dR_yx_pos_rem = jnp.einsum('ta,mtb->mab', rem_left_y, rem_right_x)
        R_raw_yx_pos_new = bundle_prev['R_raw_yx_pos'] + dR_yx_pos_add - dR_yx_pos_rem

        # Negative lags: C_yx[-τ, a, b] = sum_t Y[t,a]*X[t-τ,b]
        # dR_yx_neg[k] for k=0..m-2 (representing τ=-1..-(m-1)):
        # Added terms: Y[t] @ X[t-k-1]^T for added t
        # Removed terms: same for removed t
        # This has the same structure but with Y and X roles in the lag indices reversed.
        # Added: t = T..T+shift-1, paired with t-k-1 = T-k-1..T+shift-k-2
        # add_left for neg: Y_union[T:T+shift] (the new Y targets)
        # add_right for neg[k]: X_union[T-k-1:T-k-1+shift]
        # Removed: t = 0..shift-1, paired with t-k-1 (only valid when t >= k+1)
        # This is more complex. Let's use a different formulation.
        #
        # Actually C_yx_neg[k] = C_YX[-(k+1)] = sum_t Y[t] * X[t-(k+1)]
        # For window shift: same add/remove structure as positive lags but
        # with (Y,X) roles in the "left" and "right" swapped.
        # dR_yx_neg[k] = sum_{added t} Y[t]*X[t-(k+1)]^T - sum_{removed t} ...
        #
        # Simpler: C_YX[-τ] = sum_t Y[t+τ]*X[t] (substituting s=t+τ → t=s-τ)
        # So C_yx_neg[k] = C_YX[-(k+1)] = sum_t Y[t+k+1]*X[t]
        # This has the SAME structure as C_YX[τ] with Y and X swapped and τ=k+1:
        # C_yx_neg[k] = sum_t X[t] * Y[t+k+1]^T ... no, that transposes the result.
        #
        # Let's just use: C_yx_neg[k, a, b] = sum_t Y[t, a] * X[t-(k+1), b]
        # = sum_s Y[s+k+1, a] * X[s, b]  (s = t-k-1)
        # = (sum_s X[s, b] * Y[s+k+1, a])  — this is C_XY[k+1, b, a]
        #
        # So C_yx_neg[k] = C_XY[k+1]^T where C_XY[τ, b, a] = sum_t X[t,b]*Y[t+τ,a]
        #
        # For the update, the same add/remove pattern applies:
        # dC_yx_neg[k] = d(C_XY[k+1]^T)
        # The update for C_XY[k+1] follows the same formula as R_raw with (X, Y) swapped:
        # add: add_left_x[k+1] @ add_right_y^T
        # rem: rem_left_x @ rem_right_y[k+1]^T
        # Then transpose.

        # add_left_x for tau=k+1: X_union[T-(k+1):T-(k+1)+shift]
        # But we need k = 0..m-2, so tau = 1..m-1.
        # add_left_x_neg[k] = X_union[T-k-1:T-k-1+shift]
        add_left_x_neg_idx = (T - 1 - jnp.arange(m - 1))[:, None] + jnp.arange(shift)[None, :]
        add_left_x_neg = X_union[add_left_x_neg_idx]  # (m-1, shift, d_x)

        # rem_right_y_neg[k] = Y_union[k+1:k+1+shift]
        rem_right_y_neg_idx = (1 + jnp.arange(m - 1))[:, None] + jnp.arange(shift)[None, :]
        rem_right_y_neg = Y_union[rem_right_y_neg_idx]  # (m-1, shift, d_y)

        # dC_XY[k+1] = add_left_x_neg[k] @ add_right_y^T - rem_left_x @ rem_right_y_neg[k]^T
        dR_xy_add = jnp.einsum('mta,tb->mab', add_left_x_neg, add_right_y)  # (m-1, d_x, d_y)
        dR_xy_rem = jnp.einsum('ta,mtb->mab', rem_left_x, rem_right_y_neg)  # (m-1, d_x, d_y)
        # C_yx_neg[k] = C_XY[k+1]^T → dC_yx_neg = d(C_XY)^T
        R_raw_yx_neg_new = bundle_prev['R_raw_yx_neg'] + (dR_xy_add - dR_xy_rem).transpose(0, 2, 1)

        # Boundary X
        X_head_raw_new = X_union[shift:shift + m - 1]
        X_tail_raw_new = X_union[T + shift - m:T + shift]

        result.update({
            'S_1_xy': S_1_xy_new, 'M_lag_x': M_lag_x_new,
            'R_raw_xx': R_raw_xx_new,
            'S_right_x': S_right_x_new, 'S_left_x': S_left_x_new,
            'R_raw_yx_pos': R_raw_yx_pos_new, 'R_raw_yx_neg': R_raw_yx_neg_new,
            'X_head_raw': X_head_raw_new, 'X_tail_raw': X_tail_raw_new,
        })

    return result


def normalize_parseval_bundle(bundle, mu=None, sig=None, eps=1e-6):
    """Normalize Parseval bundle for compute_R_varmax_parseval.

    Derives all quantities needed from the raw bundle and per-window (mu, sig).
    Y is standardized to Z = (Y - mu) / sig.  X is NOT standardized.
    Cost: O(m * (d_y^2 + d_x^2 + d_y*d_x)).

    Returns
    -------
    dict with keys:
        'S_0_norm', 'S_1_yy_norm', 'C_T_yy', 'Y_head', 'Y_tail'
        and when d_x > 0:
        'S_1_xy_norm', 'C_T_xx', 'X_head', 'X_tail', 'C_yx_pos', 'C_yx_neg'
    """
    T = bundle['T']
    N = bundle['N']
    m = bundle['m']
    d_x = bundle['d_x']

    if mu is None:
        mu = bundle['total_sum_y'] / T
    if sig is None:
        var = bundle['total_sq_y'] / T - mu * mu
        sig = jnp.sqrt(jnp.maximum(var, 0.0)) + eps

    sig_outer = sig[:, None] * sig[None, :]
    mu_mu = jnp.outer(mu, mu)
    counts = (T - jnp.arange(m)).astype(jnp.float32)
    inv_sig = 1.0 / sig

    # S_0 normalization
    S_0_norm = (bundle['S_0']
                - jnp.outer(mu, bundle['M_target'])
                - jnp.outer(bundle['M_target'], mu)
                + N * mu_mu) / sig_outer

    # S_1_yy normalization
    Mj_mu = bundle['M_lag_y'][:, :, None] * mu[None, None, :]
    S_1_yy_norm = (bundle['S_1_yy']
                   - jnp.outer(mu, bundle['M_target'])[None, :, :]
                   - Mj_mu
                   + N * mu_mu[None, :, :]) / sig_outer[None, :, :]

    # C_T_yy normalization
    C_T_yy = (bundle['R_raw_yy']
              - mu[None, :, None] * bundle['S_left_y'][:, None, :]
              - mu[None, None, :] * bundle['S_right_y'][:, :, None]
              + counts[:, None, None] * mu_mu[None, :, :]) / sig_outer[None, :, :]

    # Standardized Y boundary
    Y_head = (bundle['Y_head_raw'] - mu[None, :]) * inv_sig[None, :]
    Y_tail = (bundle['Y_tail_raw'] - mu[None, :]) * inv_sig[None, :]

    result = {
        'S_0_norm': S_0_norm,
        'S_1_yy_norm': S_1_yy_norm,
        'C_T_yy': C_T_yy,
        'Y_head': Y_head,
        'Y_tail': Y_tail,
    }

    if d_x > 0 and 'R_raw_xx' in bundle:
        # S_1_xy normalization: only Y dimension is standardized
        # S_1_xy_norm[j, a, b] = (S_1_xy_raw[j, a, b] - mu[b]*M_lag_x[j, a]) / sig[b]
        # Wait: S_1_xy has shape (m, d_x, d_y) — lag_x crossed with targets (Y).
        # targets are standardized: Z_target = (Y_target - mu) / sig
        # S_1_xy_norm[j, a, b] = sum_t X_lag[j,t,a] * Z_target[t,b]
        #   = (1/sig[b]) * (S_1_xy_raw[j,a,b] - mu[b] * M_lag_x[j, a])
        S_1_xy_norm = (bundle['S_1_xy']
                       - bundle['M_lag_x'][:, :, None] * mu[None, None, :]
                       ) / sig[None, None, :]

        # C_T_xx: X is not standardized, so C_T_xx = R_raw_xx (no normalization)
        C_T_xx = bundle['R_raw_xx']

        # C_yx: C_yx[τ, a, b] = sum_t Z_Y[t, a] * X[t+τ, b]
        # = (1/sig[a]) * (R_raw_yx[τ, a, b] - mu[a] * S_left_x[τ, b])
        # where S_left_x[τ, b] = sum_{t=τ}^{T-1} X[t, b]
        # For positive lags:
        C_yx_pos = (bundle['R_raw_yx_pos']
                    - mu[None, :, None] * bundle['S_left_x'][:, None, :]
                    ) * inv_sig[None, :, None]

        # For negative lags: C_yx_neg[k, a, b] = sum_t Z_Y[t,a]*X[t-(k+1),b]
        # = (1/sig[a]) * (R_raw_yx_neg[k, a, b] - mu[a] * S_right_x[k+1, b])
        # where S_right_x[τ, b] = sum_{t=0}^{T-1-τ} X[t, b]
        # k=0 → τ=1, k=m-2 → τ=m-1
        C_yx_neg = (bundle['R_raw_yx_neg']
                    - mu[None, :, None] * bundle['S_right_x'][1:, None, :]
                    ) * inv_sig[None, :, None]

        # X boundary (not standardized)
        X_head = bundle['X_head_raw']
        X_tail = bundle['X_tail_raw']

        result.update({
            'S_1_xy_norm': S_1_xy_norm,
            'C_T_xx': C_T_xx,
            'X_head': X_head,
            'X_tail': X_tail,
            'C_yx_pos': C_yx_pos,
            'C_yx_neg': C_yx_neg,
        })

    return result


def compute_R_varmax_parseval(Pi_yy, S_0_mat, S_1_yy,
                               C_T_yy, Y_head, Y_tail,
                               Pi_yx=None, S_1_xy=None,
                               C_T_xx=None, X_head=None, X_tail=None,
                               C_yx_pos=None, C_yx_neg=None):
    """Residual scatter R via Parseval + boundary correction.

    Supports both pure VARMA (d_x=0) and VARMAX (d_x>0).
    Each quadratic term (yy, xx, yx cross) is computed as:
        Toeplitz(C_T) - head_Gram - tail_Gram
    using FFT of size 2m (independent of T).

    Per-iteration cost: O(m * (d_y^2 + d_x^2 + d_y*d_x) * log m).
    Precomputation cost: O(T * (d_y^2 + d_x^2 + d_y*d_x) * log T) once per window.

    Parameters
    ----------
    Pi_yy : (m, d_y, d_y)
    S_0_mat : (d_y, d_y)
    S_1_yy : (m, d_y, d_y)
    C_T_yy : (m, d_y, d_y) — transposed circular autocovariance of Y
    Y_head : (m-1, d_y), Y_tail : (m, d_y) — boundary segments of Y

    For d_x > 0 (all optional, pass together):
    Pi_yx : (m, d_y, d_x)
    S_1_xy : (m, d_x, d_y)
    C_T_xx : (m, d_x, d_x) — transposed circular autocovariance of X
    X_head : (m-1, d_x), X_tail : (m, d_x) — boundary segments of X
    C_yx_pos : (m, d_y, d_x) — cross-covariance at non-negative lags
    C_yx_neg : (m-1, d_y, d_x) — cross-covariance at negative lags
    """
    m, d_y, _ = Pi_yy.shape

    # --- Linear terms ---
    PS1_yy = jnp.einsum('jab,jbc->ac', Pi_yy, S_1_yy)

    # ---- Shared FFT of Pi_yy across Toeplitz-quadratic + head + tail convs ----
    n_fft = 1
    while n_fft < 2 * m:
        n_fft *= 2
    Pi_fft = jnp.fft.rfft(Pi_yy, n=n_fft, axis=0)  # (nf, d_y, d_y)

    # Build Hermitian C_T_yy kernel and FFT it
    C_full = jnp.zeros((n_fft, d_y, d_y)).at[:m].set(C_T_yy)
    if m > 1:
        C_full = C_full.at[n_fft - m + 1:].set(
            C_T_yy[1:][::-1].transpose(0, 2, 1))
    C_fft = jnp.fft.rfft(C_full, axis=0)  # (nf, d_y, d_y)

    # Toeplitz quadratic: Pi_yy^T @ H @ Pi_yy
    H_fft = jnp.einsum('fcd,fbd->fcb', C_fft, Pi_fft)
    H = jnp.fft.irfft(H_fft, n=n_fft, axis=0)[:m]
    PS2_yy_toep = jnp.einsum('iac,icb->ab', Pi_yy, H)

    # Head conv via shared Pi_fft
    L_head = Y_head.shape[0]
    Y_head_fft = jnp.fft.rfft(Y_head, n=n_fft, axis=0)
    head_fft = jnp.einsum('fab,fb->fa', Pi_fft, Y_head_fft)
    head_yy = jnp.fft.irfft(head_fft, n=n_fft, axis=0)[:L_head]

    # Tail conv: cross-correlation of Pi_yy with reversed Y_tail via shared Pi_fft
    Y_tail_rev_fft = jnp.fft.rfft(Y_tail[::-1], n=n_fft, axis=0)
    tail_fft = jnp.einsum('fb,fab->fa', Y_tail_rev_fft.conj(), Pi_fft)
    tail_yy = jnp.fft.irfft(tail_fft, n=n_fft, axis=0)[:m]

    PS2_yy = PS2_yy_toep - head_yy.T @ head_yy - tail_yy.T @ tail_yy

    R = S_0_mat - PS1_yy - PS1_yy.T + PS2_yy

    # --- Exogenous terms (d_x > 0) ---
    if Pi_yx is not None and C_T_xx is not None and C_yx_pos is not None:
        PS1_yx = jnp.einsum('jab,jbc->ac', Pi_yx, S_1_xy)

        # xx quadratic
        PS2_xx_toep = _toeplitz_quadratic(Pi_yx, C_T_xx)
        head_yx = _parseval_short_conv(Pi_yx, X_head)   # (m-1, d_y)
        tail_yx = _parseval_tail_conv(Pi_yx, X_tail)     # (m, d_y)
        PS2_xx = PS2_xx_toep - head_yx.T @ head_yx - tail_yx.T @ tail_yx

        # yx cross quadratic: pi_yy^T @ S_2_yx @ pi_yx
        PS2_yx_toep = _toeplitz_cross_quadratic(Pi_yy, Pi_yx, C_yx_pos, C_yx_neg)
        PS2_yx = PS2_yx_toep - head_yy.T @ head_yx - tail_yy.T @ tail_yx

        R = R - PS1_yx - PS1_yx.T + PS2_xx + PS2_yx + PS2_yx.T

    return R


# ============================================================
# Pack / unpack parameters
# ============================================================



# ============================================================
# Initialization via VAR
# ============================================================


# =====================================================================
#  Spectral radius of a block-companion (value only, stop-grad inside
#  the projection; no gradient needed through this)
# =====================================================================

def _build_companion(X):
    """Block-companion matrix of X ∈ R^{L, d, d}, shape (Ld, Ld)."""
    L, d, _ = X.shape
    top = jnp.concatenate([X[k] for k in range(L)], axis=1)   # (d, Ld)
    eye_block = jnp.eye((L - 1) * d, dtype=X.dtype)
    zero_col = jnp.zeros(((L - 1) * d, d), dtype=X.dtype)
    bottom = jnp.concatenate([eye_block, zero_col], axis=1)    # (Ld-d, Ld)
    return jnp.concatenate([top, bottom], axis=0)              # (Ld, Ld)



# ============================================================================
#  Heaps (2023) partial-autoregression reparametrization:
#     unconstrained M ∈ R^{p×d×d}  ⇄  stable VAR coefficients Φ_{1:p}.
# ============================================================================
#
# Composition of two layers:
#   (1) per-stage matrix contraction:  P_s = M_s (I + M_s^T M_s)^{-1/2}
#       ⇒ ‖P_s‖_2 < 1.  Analytical log|det dP/dM| = -((d+1)/2) log det(I + M^T M).
#   (2) Whittle / Ansley-Kohn / Heaps recursion (Algorithm 1 of Heaps 2023),
#       INNOVATION-ANCHORED: the innovation covariance is pinned, Σ_p = I,
#       and the variance recursion is first solved BACKWARDS for the
#       stationary variance Γ_0 = Σ_0 (see `_par_map` for the closed-form
#       Cholesky solve); the coefficient recursion then runs forward from
#       Σ_0 = Γ_0 (not from I):
#         For s=1..p:
#           Φ_{s,s} = Σ_{s-1}^{1/2} P_s Γ_{s-1}^{-1/2}
#           Φ̃_{s,s} = Γ_{s-1}^{1/2} P_s^T Σ_{s-1}^{-1/2}
#           Φ_{s,j} = Φ_{s-1,j} - Φ_{s,s} Φ̃_{s-1,s-j}     (j = 1..s-1)
#           Φ̃_{s,j} = Φ̃_{s-1,j} - Φ̃_{s,s} Φ_{s-1,s-j}
#           Σ_s = Σ_{s-1}^{1/2} (I - P_s P_s^T) Σ_{s-1}^{1/2}
#           Γ_s = Γ_{s-1}^{1/2} (I - P_s^T P_s) Γ_{s-1}^{1/2}
#       Output: Φ_j ≡ Φ_{p,j} for j = 1..p.  Guaranteed ρ(C_Φ) < 1, and —
#       because the anchoring is at the innovation end — the image over all
#       M is the FULL stable set {Φ : ρ(C_Φ) < 1}.  (The previous
#       variance-anchored initialization Σ_0 = Γ_0 = I restricted the image
#       to coefficient stacks representable with unit stationary variance;
#       e.g. for p = 1 only σ_max(Φ_1) < 1 was reachable.)
#
#   Numerical domain of validity (float64): the anchoring materializes
#   Cholesky factors of Γ_0, whose condition grows like the product of the
#   per-stage contraction factors (1-σ_max(P_s)²)^{-1/2}.  Stability of the
#   output is exact in exact arithmetic but degrades once cond(Γ_0)
#   approaches 1/eps ≈ 1e16 — deep stacks (p ≳ 24) with large ‖M‖ (per-entry
#   scale ≳ 0.8 at d ≈ 11, ≳ 3 at d ≈ 3).  Such parameter values correspond
#   to models with astronomically ill-conditioned stationary variance, far
#   outside the ridge-regularized fitting regime (verified safe at fitted
#   magnitudes, scale ≤ 0.5, p = 24, d = 11); transient optimizer excursions
#   there produce exploding losses and are rejected by the line search.
#
# References:
#   Ansley & Kohn (1986), J. Stat. Comput. Simul. 24, 99-106.
#   Heaps (2023), J. Comput. Graph. Statist. 32, 74-83.
# ============================================================================

def _chol_and_inv(A):
    """Cholesky factor `L` of symmetric PD A (so L L^T = A, lower triangular),
    plus L^{-1} via triangular solve.  Differentiable through M=0 since A is
    always strictly PD on our domain (A = I + M^T M or A = I - P P^T with
    ||P||_2 < 1)."""
    L = jnp.linalg.cholesky(A)
    L_inv = jax.scipy.linalg.solve_triangular(
        L, jnp.eye(L.shape[0], dtype=L.dtype), lower=True)
    return L, L_inv






def _par_map(M_stack):
    """Heaps Algorithm 1 (with the M→P contraction prepended),
    innovation-anchored: Σ_p = I is fixed and the variance recursion is
    solved backwards for Γ_0 before the forward coefficient pass, so the
    image over all M is the full stable set {Φ : ρ(C_Φ) < 1}.

    Implemented via `lax.scan` over the `p` stages: XLA compiles a SINGLE
    iteration body and rolls it `p` times.  Compile time is independent of
    `p`; trace time is bounded by one stage's worth of Python code.  This
    is materially faster to compile than the unrolled version for large
    `p` (e.g. p=24 for Singapore VARMA(24,24)).

    Uses Cholesky factors throughout instead of the symmetric matrix square
    root — the resulting Φ is a different specific stable VAR for any given
    M than the symmetric-sqrt version, but the map M → {Φ : ρ(C_Φ) < 1} is
    still a smooth bijection.  Cholesky is preferred because it is
    differentiable at M = 0 (the natural cold-start point), whereas the
    symmetric-sqrt path goes through `eigh` of the identity, whose JVP is
    undefined.

    Parameters
    ----------
    M_stack : (p, d, d) array.  Unconstrained.

    Returns
    -------
    Phi : (p, d, d) array.  Strictly stable VAR coefficients (ρ(C_Φ) < 1).
    """
    p = int(M_stack.shape[0])
    d = int(M_stack.shape[-1])
    I_d = jnp.eye(d, dtype=M_stack.dtype)
    j_idx = jnp.arange(p)

    def stage(carry, xs):
        # Works with CHOLESKY factors Lf, Lb of Σ_f, Σ_b (never the
        # covariances themselves): with the innovation-anchored backward
        # pass below, Σ_f_0 = Γ_0 can be very ill-conditioned near the
        # stability boundary, and triangular factors halve the
        # condition-number exposure.  Lf comes PRECOMPUTED per stage from
        # the backward pass (so the forward-error chain is consistent with
        # the anchor Σ_p = I by construction, and each triangular chain is
        # accumulated only once); Lb is carried and updated forward.
        Phi, Phi_tilde, Lb, s_idx = carry
        M_s, Lf = xs

        # (1) Contraction:  P_s = M_s L_A^{-T} with L_A L_A^T = I + M_s^T M_s.
        A_M = I_d + M_s.T @ M_s
        L_A, L_A_inv = _chol_and_inv(A_M)
        P_s = M_s @ L_A_inv.T

        # (2) Triangular inverses of the Cholesky factors.
        Lf_inv = jax.scipy.linalg.solve_triangular(Lf, I_d, lower=True)
        Lb_inv = jax.scipy.linalg.solve_triangular(Lb, I_d, lower=True)

        Phi_ss       = Lf @ P_s @ Lb_inv
        Phi_tilde_ss = Lb @ P_s.T @ Lf_inv

        # Vectorized "for j in range(s)" body.  Heaps update is
        #   Phi[j]      ← Phi[j]      - Phi_ss       @ Phi_tilde[s-1-j]
        #   Phi_tilde[j] ← Phi_tilde[j] - Phi_tilde_ss @ Phi[s-1-j]
        # We gather Phi[s-1-j] and Phi_tilde[s-1-j] for all j in [0, p),
        # then mask out positions j ≥ s (those stay at the old value).
        rev_idx = s_idx - 1 - j_idx                      # (p,)
        rev_idx_safe = jnp.where(rev_idx >= 0, rev_idx, 0)
        Phi_tilde_g = Phi_tilde[rev_idx_safe]            # (p, d, d)
        Phi_g       = Phi[rev_idx_safe]                  # (p, d, d)
        delta_Phi       = jnp.einsum('ab,kbc->kac', Phi_ss,       Phi_tilde_g)
        delta_Phi_tilde = jnp.einsum('ab,kbc->kac', Phi_tilde_ss, Phi_g)
        mask = (j_idx < s_idx)[:, None, None]
        Phi_new       = jnp.where(mask, Phi       - delta_Phi,       Phi)
        Phi_tilde_new = jnp.where(mask, Phi_tilde - delta_Phi_tilde, Phi_tilde)

        # Place the new diagonal block at row s_idx.
        Phi_new       = Phi_new.at[s_idx].set(Phi_ss)
        Phi_tilde_new = Phi_tilde_new.at[s_idx].set(Phi_tilde_ss)

        # Update the Cholesky factor of Σ_b: Σ_b_new = Lb B Lb^T with
        # B = L_B L_B^T gives chol(Σ_b_new) = Lb L_B (product of lower
        # triangulars with positive diagonals).  Σ_f is not updated here:
        # its per-stage factors come from the backward pass.
        LBb = jnp.linalg.cholesky(I_d - P_s.T @ P_s)
        Lb_new = Lb @ LBb

        new_carry = (Phi_new, Phi_tilde_new, Lb_new, s_idx + 1)
        return new_carry, None

    # Derive the initial carry from M_stack so it inherits any shard_map
    # `{V:axis}` mantle.  Outside shard_map this is a no-op (zeros are
    # numerically identical and I_d + zeros = I_d); inside shard_map it
    # ensures the scan's input/output carry types match (otherwise the
    # body's outputs would carry a varying tag the constant init lacks).
    _zero = M_stack * 0.0
    Phi_init       = _zero
    Phi_tilde_init = _zero
    I_d_v          = I_d + _zero[0]

    # --- Backward variance pass (innovation anchoring). ---
    # Pin the innovation covariance Σ_p = I and solve the forward-error
    # recursion  Σ_s = L_{s-1} (I - P_s P_s^T) L_{s-1}^T,  L_{s-1} =
    # chol(Σ_{s-1}),  backwards for Σ_{s-1}.  With B_s := I - P_s P_s^T =
    # L_B L_B^T, the unique solution with lower-triangular positive-diagonal
    # factor is  L_{s-1} = chol(Σ_s) L_B^{-1}  (a product of lower
    # triangulars with positive diagonals is again one, so it IS the
    # Cholesky factor of Σ_{s-1} = L_{s-1} L_{s-1}^T, and the forward
    # recursion reproduces Σ_s exactly).  Two Choleskys and a triangular
    # product per stage; smooth at M = 0, where P = 0, B = I and the pass
    # is the identity.  The final carry Σ_0 = Γ_0 is the stationary
    # variance consistent with innovation covariance I; anchoring here
    # (rather than Γ_0 = I) makes the coefficient image the full stable
    # set (Ansley & Kohn 1986; Heaps 2023).
    def _contract(M_s):
        A_M = I_d + M_s.T @ M_s
        _, L_A_inv = _chol_and_inv(A_M)
        return M_s @ L_A_inv.T

    P_stack = jax.vmap(_contract)(M_stack)

    def back_stage(L_next, P_s):
        # Carry the Cholesky factor of Σ directly:
        #   L_s = L_{s+1} L_B^{-1},  B = I - P_{s+1} P_{s+1}^T = L_B L_B^T,
        # and emit it, so ys[s] = chol(Σ_f_s) — exactly the factor the
        # forward coefficient pass needs at stage s.
        B = I_d - P_s @ P_s.T
        _, L_B_inv = _chol_and_inv(B)
        L_s = L_next @ L_B_inv
        return L_s, L_s

    L0, Lf_stack = jax.lax.scan(back_stage, I_d_v, P_stack, reverse=True)
    # Lf_stack[s] = chol(Σ_f_s);  L0 = Lf_stack[0] = chol(Γ_0) = chol(Σ_b_0).

    init_carry = (Phi_init, Phi_tilde_init, L0,
                   jnp.array(0, dtype=jnp.int32))
    (Phi_out, _, _, _), _ = jax.lax.scan(stage, init_carry, (M_stack, Lf_stack))
    return Phi_out


def _par_logabsdet_jac(M_stack):
    """Scalar log|det d Phi / d M| for the PAR map, via JAX forward-mode autodiff
    plus a single slogdet on a (p d², p d²) matrix.

    Cost: p d² JVPs through `_par_map` (cheap — Algorithm 1 itself is O(p² d³))
    plus one slogdet on an N×N matrix with N = p d²  (≈ 100ms for p=24, d=8).

    A closed-form formula exists but is non-trivial to derive correctly for the
    multivariate case; the autodiff path is exact and fast enough here
    (one call per outer fit, NOT per L-BFGS step — see _par_state_unpack).
    """
    p, d, _ = M_stack.shape
    N = p * d * d
    M_flat = M_stack.reshape(N)

    def _f_flat(M_flat_in):
        return _par_map(M_flat_in.reshape(p, d, d)).reshape(N)

    J = jax.jacfwd(_f_flat)(M_flat)
    _, log_abs_det = jnp.linalg.slogdet(J)
    return log_abs_det



def _par_state_unpack(x, p, q, d_y, compute_logjac=False):
    """Map the unconstrained PAR state `x = [M_Φ.ravel(); M_Θ.ravel()]` (length
    (p+q) d²) into the VARMA parameters (Φ_{1:p}, Θ_{1:q}) and an optional
    log-Jacobian of the reparametrization.

    Cholesky-based PAR map (differentiable at M=0); the log-Jacobian is just
    `log|det dΦ/dM_Φ| + log|det dΘ/dM_Θ|`.  Π is no longer materialised here —
    callers form the truncated AR(∞) directly from (Φ, Θ) via
    `compute_Pi_yy_from_phi`.
    """
    n_pi = p * d_y * d_y
    n_theta = q * d_y * d_y
    M_phi = x[:n_pi].reshape(p, d_y, d_y)
    M_theta = x[n_pi:n_pi + n_theta].reshape(q, d_y, d_y)

    par_map_fn = _par_map
    logjac_fn = _par_logabsdet_jac

    Phi = par_map_fn(M_phi)
    # q=0 (pure VAR): the MA block is empty; the PAR map can't index an empty
    # axis, and Θ is just the empty array (no MA), so skip the map entirely.
    Theta = par_map_fn(M_theta) if q > 0 else M_theta

    if compute_logjac:
        lj_theta = logjac_fn(M_theta) if q > 0 else jnp.zeros((), dtype=x.dtype)
        log_jac = logjac_fn(M_phi) + lj_theta
    else:
        log_jac = jnp.zeros((), dtype=x.dtype)
    return Phi, Theta, log_jac


# ============================================================================
# Module-level stable-jit cores for the rolling JMAP fit.  Structural
# params (p..) + prior-MODE flags are STATIC; window stats, prior VALUES, precond,
# scale, h are TRACED.  Defined once at module scope so repeated fit calls in one
# process REUSE compiled executables (no per-fit-call re-JIT).  `precond` is always
# passed (ones ⇒ exactly the no-precondition path), so no static precond branch.
# ============================================================================
def _rolling_M_loss(x_M, p, q, d_y, m, has_b1d, has_phi1, has_th1, ng4,
                    S0, S1, C, Yh, Yt, N, Psi_0, nu_0, a4, b4, a0, b1p, b1t, phi1v, th1v):
    """Σ-marginalized JMAP loss + PAR-shrinkage prior (module-level form of _loss_M_core)."""
    n_pi = p * d_y * d_y; n_th = q * d_y * d_y
    pdd = {'C_T_yy': C, 'Y_head': Yh, 'Y_tail': Yt}
    diag1 = jnp.eye(d_y)[None, :, :]; off1 = 1.0 - diag1
    data = _varmax_joint_M_prior_marg_loss(
        x_M, p, q, d_y, m, S0, S1, pdd, Psi_0, nu_0, N,
        sigma_phi_d=1e8, sigma_phi_o=1e8, sigma_th_d=1e8, sigma_th_o=1e8)
    Mphi = x_M[:n_pi].reshape(p, d_y, d_y)
    Mth = x_M[n_pi:n_pi + n_th].reshape(q, d_y, d_y)
    ridge = 0.0; extra = 0.0
    if has_b1d:
        extra = extra + (a0 + d_y / 2.0) * jnp.log(b1p + 0.5 * jnp.sum(jnp.diagonal(Mphi[0]) ** 2))
        S_phid = jnp.sum(Mphi[1:] ** 2 * diag1) if p > 1 else jnp.asarray(0.0)
    elif has_phi1:
        ridge = ridge + 0.5 * jnp.sum(jnp.diagonal(Mphi[0]) ** 2) / phi1v
        S_phid = jnp.sum(Mphi[1:] ** 2 * diag1) if p > 1 else jnp.asarray(0.0)
    else:
        S_phid = jnp.sum(Mphi ** 2 * diag1)
    if q == 0:
        S_thd = jnp.asarray(0.0)
    elif has_b1d:
        extra = extra + (a0 + d_y / 2.0) * jnp.log(b1t + 0.5 * jnp.sum(jnp.diagonal(Mth[0]) ** 2))
        S_thd = jnp.sum(Mth[1:] ** 2 * diag1) if q > 1 else jnp.asarray(0.0)
    elif has_th1:
        ridge = ridge + 0.5 * jnp.sum(jnp.diagonal(Mth[0]) ** 2) / th1v
        S_thd = jnp.sum(Mth[1:] ** 2 * diag1) if q > 1 else jnp.asarray(0.0)
    else:
        S_thd = jnp.sum(Mth ** 2 * diag1)
    S4 = (S_phid, jnp.sum(Mphi ** 2 * off1), S_thd, jnp.sum(Mth ** 2 * off1))
    pen = ridge + extra
    for ag, bg, Sg, ng in zip(a4, b4, S4, ng4):
        pen = pen + (ag + ng / 2.0) * jnp.log(bg + Sg / 2.0)
    return data + pen





# ============================================================
# Losses, predictors, and evaluation
# ============================================================

# BCSS-2 inner-core splitting coefficient (Blanes-Casas-Sanz-Serna 2014,
# SIAM J. Sci. Comput. 36(4) A1556, arXiv:1405.3153, eq. 5.4): palindromic
#   B(b1)-A(1/2)-B(1-2 b1)-A(1/2)-B(b1)  with b1 = (3 - sqrt(3))/6.
# Order-2 like Verlet but with a smaller leading error constant, so the step
# size can be inflated ≈1.5× at matched energy error.  Consumed by the
# inline BCSS-2 chain step in `varmax._run_chain_par_jit`.
_BCSS2_B1 = (3.0 - jnp.sqrt(3.0)) / 6.0


def _compute_A_from_Pi_varmax(Pi_yy, Pi_yx, h_max, m, d_y, d_x):
    """Compute exact effective predictors A_yy^{(h)}, A_yx^{(h)} for VARMAX.

    Fast recursion that avoids the O(m^2 d_y^2) intermediate G_yy matrix.

    Recursion (derived from the multi-step prediction formula):
      A_yy^{(1)}_j = Pi_yy[j]
      A_yy^{(h+1)}_j = sum_{l=0}^{h-1} Pi_yy[l] @ A_yy^{(h-l)}_j + Pi_yy[j+h]

      A_yx^{(1)}_j = Pi_yx[j]
      A_yx^{(h+1)}_j = sum_{l=0}^{h-1} Pi_yy[l] @ A_yx^{(h-l)}_j + Pi_yx[j+h]

    Cost: O(m * d_y^3 * h_max^2) — independent of m^2.
    Memory: O(h_max * m * d_y^2) — no (m, m, d_y, d_y) intermediate.

    Returns (h_max, m, d_y, d_y) and (h_max, m, d_y, d_x).
    """
    # Pad Pi to m + h_max so Pi[j+h] is always valid (zero beyond m)
    Pi_yy_pad = jnp.concatenate([Pi_yy, jnp.zeros((h_max, d_y, d_y))], axis=0)
    Pi_yx_pad = jnp.concatenate([Pi_yx, jnp.zeros((h_max, d_y, d_x))], axis=0)

    # A_yy_all[h, j] = A^{(h+1)}_j, stored for h = 0..h_max-1
    # Initialize: A^{(1)}_j = Pi_yy[j]
    A_yy_list = [Pi_yy_pad[:m]]  # A^{(1)}, shape (m, d_y, d_y)
    A_yx_list = [Pi_yx_pad[:m]]  # A^{(1)}_yx

    for h in range(1, h_max):
        # A^{(h+1)}_j = sum_{l=0}^{h-1} Pi_yy[l] @ A^{(h-l)}_j + Pi[j+h]
        # Pi_yy[:h] has shape (h, d_y, d_y)
        # A_reversed = [A^{(h)}, A^{(h-1)}, ..., A^{(1)}] — h matrices
        A_rev = jnp.stack([A_yy_list[h - 1 - l] for l in range(h)])  # (h, m, d_y, d_y)
        # sum_l Pi[l] @ A_rev[l, j]: einsum 'lab, ljbc -> jac'
        conv_yy = jnp.einsum('lab,ljbc->jac', Pi_yy_pad[:h], A_rev)  # (m, d_y, d_y)
        A_yy_new = conv_yy + Pi_yy_pad[h:h + m]
        A_yy_list.append(A_yy_new)

        # Same for yx
        A_yx_rev = jnp.stack([A_yx_list[h - 1 - l] for l in range(h)])
        conv_yx = jnp.einsum('lab,ljbc->jac', Pi_yy_pad[:h], A_yx_rev)  # (m, d_y, d_x)
        A_yx_new = conv_yx + Pi_yx_pad[h:h + m]
        A_yx_list.append(A_yx_new)

    A_yy_all = jnp.stack(A_yy_list)  # (h_max, m, d_y, d_y)
    A_yx_all = jnp.stack(A_yx_list)  # (h_max, m, d_y, d_x)

    return A_yy_all, A_yx_all


def aeff_from_phi_theta(Phi_1p, Theta_1q, m, h_max):
    """Iterated VAR(m) h-step predictors A^{(1..h_max)} of a VARMA(p, q).

    One canonical place for the whole forecast chain, so callers (benchmarks,
    oracles) never re-derive it:

        (Φ, Θ)  --compute_Pi_yy_from_phi-->  Π_{1:m}   (truncated infinite-VAR, scan-free FFT)
                --_compute_A_from_Pi_varmax-->  A^{(h)}

    The returned coefficients satisfy
        E[Z_{t+h} | Z_{≤t}] = Σ_{j=0}^{m-1} A^{(h)}_j Z_{t-j},
    i.e. applying them is exactly iterating the truncated VAR(m) forward h
    steps.  This is the *same* object the rolling fits store in
    ``result['A_eff']`` (built internally from the fitted PAR state), so the
    two are interchangeable and there is no separate predictor to maintain.

    Parameters
    ----------
    Phi_1p : (p, d, d) — AR coefficient matrices.
    Theta_1q : (q, d, d) — MA coefficient matrices.
    m, h_max : int — VAR truncation length and maximum forecast horizon.

    Returns
    -------
    A_eff : (h_max, m, d, d) — iterated VAR(m) h-step predictor coefficients.
    """
    Phi_1p = jnp.asarray(Phi_1p)
    Theta_1q = jnp.asarray(Theta_1q)
    d_y = Phi_1p.shape[1]
    Pi_1m = compute_Pi_yy_from_phi(Phi_1p, Theta_1q, m)    # (Φ, Θ) → Π_{1:m}, scan-free (FFT)
    A_eff, _ = _compute_A_from_Pi_varmax(                  # iterate → A^{(h)}
        Pi_1m, jnp.zeros((m, d_y, 0)), h_max, m, d_y, 0)
    return A_eff


def eval_hourly_origins_mse(Z, A_stack_per_origin, origin_hours, m, h_max):
    """Predictive MSE at specified forecast origins (general iterated VAR(m)).

    Despite the historical "hourly" name (from the Singapore/Beijing
    benchmarks), this is a domain-agnostic iterated-VAR(m) forecast evaluator:
    it applies the h-step predictors A^{(h)} (from `aeff_from_phi_theta` or a
    fit's result['A_eff']) at arbitrary integer origins.  The public alias
    `eval_var_m_forecast_mse` exposes it under a name-neutral identity.

    Each origin t ∈ origin_hours uses AR history Z[t-m+1 : t+1] (m steps
    ending at t) and an origin-specific predictor A_stack_per_origin[k] to
    predict Z[t+1 : t+h_max+1].  Origins are independent — no overlap bug.

    Parameters
    ----------
    Z : (T, d_y) jnp array — standardized series.
    A_stack_per_origin : (n_origins, h_max, m, d_y, d_y)
        One effective predictor per origin.  For regimes that refit less
        frequently than hourly, broadcast the same A_eff across consecutive
        origins (e.g. 24 copies for daily refits, 168 for weekly, etc.).
    origin_hours : list/array of ints — absolute hour indices.
    m, h_max : int.

    Returns
    -------
    mse : (n_origins, h_max) numpy array.  Element (k, h) is the squared-
          error of the (k)-th origin's h-step forecast, averaged over d_y.
    """
    origin_hours = np.asarray(origin_hours, dtype=np.int64)

    # AR-history index: (n_origins, m).  Convention: lag j (0=most recent,
    # m-1=oldest), i.e., ar_idx[:, j] corresponds to Z[t-j].  Matches the
    # A_eff predictor's lag convention.
    ar_idx = origin_hours[:, None] - np.arange(m)[None, :]     # (n_origins, m)
    # Target index: (n_origins, h_max), t+1..t+h_max.
    tgt_idx = origin_hours[:, None] + np.arange(1, h_max + 1)[None, :]

    Z_jax = jnp.asarray(Z)
    y_bufs = Z_jax[ar_idx]       # (n_origins, m, d_y)
    targets = Z_jax[tgt_idx]     # (n_origins, h_max, d_y)
    A_arr = jnp.asarray(A_stack_per_origin)

    def _one(A_eff_h, y_buf, target_h):
        # A_eff_h: (h_max, m, d_y, d_y); y_buf: (m, d_y); target_h: (h_max, d_y)
        preds = jnp.einsum('hjab,jb->ha', A_eff_h, y_buf)
        return jnp.mean((target_h - preds) ** 2, axis=1)       # (h_max,)

    mse_origin = jax.jit(jax.vmap(_one))(A_arr, y_bufs, targets)
    return np.asarray(mse_origin)                               # (n_origins, h_max)


# Name-neutral alias: `eval_hourly_origins_mse` is a general iterated-VAR(m)
# forecast evaluator (see its docstring); non-hourly callers should prefer this.
eval_var_m_forecast_mse = eval_hourly_origins_mse



def eval_original_scale_mse(
        Z, A_stack_per_origin, origin_hours_z, m, h_max,
        Y_trans, roll_mu_z, roll_sig_z, sigma_global, *,
        differenced=True, diff_lag=24, target_valid_mask=None):
    """Per-origin per-horizon predictive MSE in the *original-variable* scale.

    The model is fit on a standardized series Z; predictions in Z-space are
    converted back to the log-transformed but undifferenced series Y_trans
    by inverting (i) the rolling-window standardization (using the
    forecast-origin's parameters) and (ii) the optional lag-`diff_lag`
    differencing.  Errors are then divided by `sigma_global` (per
    component) so each variable contributes on a comparable scale, and
    averaged over components to give an MSE per (origin, horizon).

    Parameters
    ----------
    Z : (T_z, d) array — standardized series the model was fit on.
    A_stack_per_origin : (n_origins, h_max, m, d, d)
        Origin-specific predictor.
    origin_hours_z : list/array of ints — origin indices in the Z timeline.
    m, h_max : int.
    Y_trans : (T_y, d) array — log-transformed, *undifferenced*, *not
        rolling-standardized* series.  When `differenced=True`,
        `T_y = T_z + diff_lag`; when `differenced=False`, `T_y = T_z`.
    roll_mu_z, roll_sig_z : (T_z, d) arrays — rolling-standardization
        parameters used to produce Z.  The forecast at origin `t` is
        un-standardized with `roll_mu_z[t]`, `roll_sig_z[t]`.
    sigma_global : (d,) array — per-component reference std for the
        error scaling.  Typically `Y_trans.std(axis=0)` over the whole
        series, so each variable's MSE contribution has unit weight.
    differenced : bool — whether Z was produced via a lag-`diff_lag`
        difference.  If True, the Z-space prediction is added to the
        anchor `Y_trans[origin + h]` (in Y_trans timeline) to recover
        `Y_trans_hat[origin + h + diff_lag]`.

    Returns
    -------
    mse_origin : (n_origins, h_max) numpy array — element (k, h) is the
        original-scale MSE of the k-th origin's h-step forecast,
        averaged over the d components after per-component rescaling
        by `sigma_global`.
    """
    origin_hours_z = np.asarray(origin_hours_z, dtype=np.int64)
    ar_idx = origin_hours_z[:, None] - np.arange(m)[None, :]    # (n_origins, m)

    Z_jax = jnp.asarray(Z)
    y_bufs = Z_jax[ar_idx]                                       # (n_origins, m, d)
    A_arr = jnp.asarray(A_stack_per_origin)

    def _pred(A_eff_h, y_buf):
        return jnp.einsum('hjab,jb->ha', A_eff_h, y_buf)

    Z_hat_all = jax.jit(jax.vmap(_pred))(A_arr, y_bufs)          # (n_origins, h_max, d)
    Z_hat_all = np.asarray(Z_hat_all)

    h_arr = np.arange(1, h_max + 1)[None, :]                     # (1, h_max)
    Y_trans = np.asarray(Y_trans)
    roll_mu_z = np.asarray(roll_mu_z)
    roll_sig_z = np.asarray(roll_sig_z)

    # Invert rolling-window standardization using the TARGET time's params
    # (i.e. the params that were used to standardize the target itself
    # when the Z series was constructed).  This is exact for the global
    # rolling case (params drift slowly anyway) and *crucial* for the
    # hour-of-day-specific case (params vary by hour-of-day; using the
    # origin's params would mismatch the target's hour and inflate the
    # error).  In the standard forecasting setting, `roll_mu_z[t+h]`
    # only depends on data available at the forecast origin (past
    # window of the same hour-of-day), so this is causally valid.
    target_idx_z = origin_hours_z[:, None] + h_arr               # (n_origins, h_max)
    mu_t = roll_mu_z[target_idx_z]                                # (n_origins, h_max, d)
    sig_t = roll_sig_z[target_idx_z]                              # (n_origins, h_max, d)
    Y_pred = Z_hat_all * sig_t + mu_t                             # (n_origins, h_max, d)

    if differenced:
        # Z timeline index t  ↔  Y_trans index (t + diff_lag).
        # Y_diff[t+h] = Y_trans[t+h+lag] - Y_trans[t+h].
        anchor_idx = target_idx_z                                # in Y_trans timeline
        target_idx_y = anchor_idx + diff_lag                     # in Y_trans timeline
        Y_anchor = Y_trans[anchor_idx]                           # (n_origins, h_max, d)
        Y_trans_hat = Y_pred + Y_anchor
        Y_trans_actual = Y_trans[target_idx_y]
    else:
        # Z timeline index t = Y_trans index t.
        Y_trans_hat = Y_pred
        Y_trans_actual = Y_trans[target_idx_z]

    sigma_global = np.asarray(sigma_global).reshape(1, 1, -1)
    err = (Y_trans_hat - Y_trans_actual) / sigma_global          # (n_origins, h_max, d)
    if target_valid_mask is not None:
        # Exclude imputed/missing targets from the score (mask indexed at the target time, differenced=False).
        vmask = np.asarray(target_valid_mask)[target_idx_z]      # (n_origins, h_max, d) bool
        e2 = np.asarray(err) ** 2
        sse = np.where(vmask, e2, 0.0).sum(axis=2)               # (n_origins, h_max) sum of valid sq-errors
        cnt = vmask.sum(axis=2).astype(float)                    # (n_origins, h_max) # valid series
        return np.stack([sse, cnt], axis=-1)                     # (n_origins, h_max, 2)
    return (err ** 2).mean(axis=2)                                # (n_origins, h_max)


def _varmax_joint_M_prior_marg_loss(
        M_vec, p, q, d_y, m,
        S_0_mat, S_1_yy, pdata, Psi_0, nu_0, N,
        sigma_phi_d=1.0, sigma_phi_o=0.2,
        sigma_th_d=0.5, sigma_th_o=0.1):
    """JMAP loss: Σ analytically marginalized (IW conjugacy) + a FIXED-σ²
    Gaussian ridge prior on the PAR coordinates M_Φ, M_Θ (4 groups Φ/Θ ×
    diag/off).

    Model, in the PAR's unconstrained space:
        M_g ~ N(0, σ_g² I)   for g ∈ {Φ-diag, Φ-off, Θ-diag, Θ-off}
        (Π, Θ) = T(M)        via PAR + Box-Jenkins (Heaps)
        y_t | M, Σ ~ Gaussian VARMA(p,q),   Σ ~ IW(Ψ₀, ν₀).
    Marginalizing Σ (matrix-t / IW conjugacy) gives the log-det term
    `((ν₀+N)/2)·log|Ψ₀ + R(Π(M),Θ(M))|`; the coefficient prior adds the
    quadratic ridge penalty `½‖M_g‖²/σ_g²` per group.

    The 4 σ's are passed in; the PAR-shrinkage caller sets them to ∞ (1e8) to get
    the pure Σ-marginalized data NLL and adds its own prior separately.  (Smaller
    σ = stronger shrinkage if used directly.)  Diagonal groups carry
    the AR/MA persistence (large M → large σ_*_d); off-diagonal cross-terms are
    near-noise (small σ_*_o); Θ (MA, where the ρ_Θ→1 escape lives) usually wants
    more shrinkage than Φ.  This plain fixed prior (NOT N-scaled) washes out as
    N→∞ — consistent Bayesian behaviour — and its light (quadratic) tails
    penalize large coefficients ∝‖M‖², curbing the MA escape.

    No Jacobian correction is needed for MCMC in M-coords: the prior is defined
    directly on M, so `p(M | y)` is sampled directly and pushed forward to
    (Π, Θ) via the PAR map (a stability-respecting implicit Heaps prior).

    State vector: [M_Φ | M_Θ] (n_pi + n_theta dims), the unconstrained PAR coords.
    """
    n_pi = p * d_y * d_y
    n_theta = q * d_y * d_y
    M_phi = M_vec[:n_pi].reshape(p, d_y, d_y)
    M_theta = M_vec[n_pi:n_pi + n_theta].reshape(q, d_y, d_y)

    # PAR forward map: M → (Π, Θ).  No Jacobian (prior is defined on M).
    Phi_1p, Theta_1q, _ = _par_state_unpack(
        M_vec, p, q, d_y, compute_logjac=False)

    # Σ-marginalized matrix-t likelihood at (Φ(M), Θ(M)); scan-free AR(∞).
    Pi_yy = compute_Pi_yy_from_phi(Phi_1p, Theta_1q, m)
    R = compute_R_varmax_parseval(
        Pi_yy, S_0_mat, S_1_yy,
        pdata['C_T_yy'], pdata['Y_head'], pdata['Y_tail'])
    Psi_post = Psi_0 + R
    Psi_post = (Psi_post + Psi_post.T) / 2.0 + 1e-10 * jnp.eye(d_y)
    loss = ((nu_0 + N) / 2.0) * stable_log_det_pd(Psi_post)

    # Fixed-σ² Gaussian ridge penalty: ½‖M_g‖²/σ_g² per group (diag / off-diag).
    diag_mask = jnp.eye(d_y)[None, :, :]
    offdiag_mask = 1.0 - diag_mask
    loss = loss + 0.5 * jnp.sum((M_phi ** 2) * diag_mask) / sigma_phi_d ** 2
    loss = loss + 0.5 * jnp.sum((M_phi ** 2) * offdiag_mask) / sigma_phi_o ** 2
    loss = loss + 0.5 * jnp.sum((M_theta ** 2) * diag_mask) / sigma_th_d ** 2
    loss = loss + 0.5 * jnp.sum((M_theta ** 2) * offdiag_mask) / sigma_th_o ** 2
    return loss





# ================================================================================================== #
#  GENERAL SEASONAL VARMAX  (the one model: VARMA / VARMAX / seasonal VARMA / seasonal VARMAX)        #
#  ------------------------------------------------------------------------------------------------  #
#  Multiplicative seasonal VARMAX(p,q)x(P,Q)_s with lagged exogenous X (s_x lags):                    #
#       Phi_s(B^s) Phi(B) Z_t  =  B_x(B) x_t  +  Theta_s(B^s) Theta(B) a_t                            #
#  Each of the four AR/MA factors is PAR-parametrized (stable/invertible by construction); the        #
#  regular x seasonal factors are convolved to dense (Phi_full, Theta_full) and fed to the existing   #
#  Parseval truncation.  PRIOR: a single Gaussian RIDGE -- per-group fixed sigma^2 (diag/off-diag per #
#  factor; B_direct/B_indirect for exo) with an OPTIONAL lag-1 own-diagonal carve-out on the regular  #
#  Phi_1/Theta_1 (fixed var, default 4).  NO Student-t / coefficient-variance marginalization.        #
#  Special cases:  P=Q=0 -> (non-seasonal) VARMAX ;  d_x=0 -> seasonal VARMA ;  both -> VARMA.        #
#  State layout (flat):  [ M_phi(p) | M_phiS(P) | M_theta(q) | M_thetaS(Q) | B(s_x, d, d_x) ].        #
# ================================================================================================== #

SPR_CAP_DEFAULT = float(os.environ.get('SPR_CAP', '0.995'))
_SPR_CAP = None            # None -> full stable set (unconstrained); else c in (0,1): {spr < c}


def set_spr_cap(c):
    """Set (or clear with None) the PAR spectral-radius cap: a FIXED, mild numerical safeguard
    (default SPR_CAP_DEFAULT = 0.995) keeping the AR(inf) truncation well conditioned near the
    stability boundary.  It is NOT a theory quantity -- the theory's feasible set is the fixed ball
    K_B, whose compactness already bounds the attained spectral radius away from 1 -- and it never
    binds in practice (fitted spectral radii stay near 0.8).  Read at TRACE time, so it is baked
    into the compiled executables: set it ONCE per structure before fitting."""
    global _SPR_CAP
    _SPR_CAP = None if c is None else float(c)


_KB_RADIUS = float(os.environ.get('KB_RADIUS', '100')) or None   # B in K_B = {|psi|_2 <= B}; 0 disables


def set_kb_radius(B):
    """Set (or disable with None/0) the K_B radius.  Read at TRACE time, like the cap: set ONCE
    per structure before fitting."""
    global _KB_RADIUS
    _KB_RADIUS = None if (B is None or float(B) <= 0) else float(B)


def _kb_squash(x):
    """theta = sigma_B(psi) = B psi / sqrt(B^2 + |psi|_2^2): smooth bijection from R^Dn onto the
    open ball int K_B (the scalar analogue of the PAR contraction).  The optimizer runs
    unconstrained in psi; composing the loss with sigma_B makes the fitted PAR parameter literally
    K_B-valued, matching the theory's feasible set without a projection step.  On fits away from
    the unit root (the synthetic and retail benchmarks) norms stay below ~23 and sigma_B is close
    to the identity; on the near-unit-root seasonal panels the PAR coordinates grow large, sigma_B
    saturates, and B (default 100) acts as the persistence bound the theory assigns to K_B."""
    if _KB_RADIUS is None:
        return x
    B = _KB_RADIUS
    return x * (B / jnp.sqrt(B * B + jnp.sum(x * x)))


def kb_unsquash(theta):
    """psi = sigma_B^{-1}(theta) = B theta / sqrt(B^2 - |theta|_2^2) (host-side).  Only needed to
    reuse a PAR-space parameter (e.g. an old checkpoint's x, saved before the squash existed) as an
    exact warm start; new checkpoints store psi and need no conversion."""
    th = np.asarray(theta, float)
    if _KB_RADIUS is None:
        return th
    B = _KB_RADIUS; n2 = float(np.sum(th * th))
    assert n2 < B * B, f"|theta|={np.sqrt(n2):.3f} not inside K_B (B={B:g})"
    return th * (B / np.sqrt(B * B - n2))


def _kb_pen(st, vvec):
    """Ridge penalty evaluated on the SQUASHED state theta = sigma_B(psi), so prior and likelihood
    see the same K_B-valued parameter (the estimator is argmin over K_B of NLL + ridge)."""
    th = _kb_squash(st)
    return 0.5 * jnp.sum(th * th / vvec)


def residual_scatter(Z, Pi_yy):
    """R = sum_t a_t a_t' for a_t = z_t - sum_j Pi_j z_{t-j} (time domain; m<<T so this is cheap)."""
    Z = np.asarray(Z, float); Pi = np.asarray(Pi_yy, float); m = Pi.shape[0]; T = Z.shape[0]
    idx = np.arange(m, T)[:, None] - np.arange(1, m + 1)[None, :]
    A = Z[m:] - np.einsum('jab,njb->na', Pi, Z[idx])
    return A.T @ A, A.shape[0]


def sigma_capped(R, N, Psi_0, nu_0, cond_max=100.0):
    """IW posterior-mean Sigma-hat = (Psi_0 + R)/(nu_0 + N) with its CONDITION NUMBER CAPPED:
    eigenvalues floored at lam_max/cond_max.  With limited data the small eigenvalues of the
    residual scatter are badly estimated, and whitening by them would amplify noise; the floor
    keeps the whitening well posed.  Returns (Sigma_capped, cond_before, cond_after)."""
    S = (np.asarray(Psi_0, float) + np.asarray(R, float)) / (float(nu_0) + float(N))
    S = 0.5 * (S + S.T)
    w, U = np.linalg.eigh(S)
    c0 = float(w.max() / max(w.min(), 1e-300))
    wc = np.maximum(w, w.max() / float(cond_max))
    return (U * wc) @ U.T, c0, float(wc.max() / wc.min())


def whiten(Z, Sigma):
    """(Z L^-T, L, L^-1) with Sigma = L L': rows of the returned array are L^-1 z_t, so the
    whitened process has innovation covariance ~ I.  Coefficients map by SIMILARITY,
    Pi_j = L Pi~_j L^-1 (spectral radius, stability and the PAR structure are preserved)."""
    L = np.linalg.cholesky(np.asarray(Sigma, float))
    Li = np.linalg.inv(L)
    return np.asarray(Z, float) @ Li.T, L, Li


def _sx_par(M, k):                                          # PAR-map a factor stack (identity if empty)
    if k == 0:
        return M
    A = _par_map(M)
    if _SPR_CAP is not None:                                # tau_T = S_c o tau: Phi_j -> c^j Phi_j scales the
        A = A * (_SPR_CAP ** jnp.arange(1, k + 1, dtype=A.dtype))[:, None, None]   # companion spectrum by
    return A                                                # EXACTLY c, so tau_T is a diffeo onto {spr < c}


def _seasonal_coeffs(C, C_s, k, K, d, s):
    """Dense +-convention coefficients of (I - sum C_i B^i)(I - sum C_s_j B^{s j}) -> (k + s*K, d, d).
    k=0 => pure seasonal; K=0 => regular only (returns C unchanged, so P=Q=0 reduces to plain VARMA)."""
    if K == 0:
        return C
    I = jnp.eye(d)
    A_reg = jnp.concatenate([I[None], -C], axis=0) if k > 0 else I[None]          # operator [I, -C_1, ...]
    L = k + s * K
    A_full = jnp.zeros((L + 1, d, d)).at[:k + 1].set(A_reg)
    prods = jnp.einsum('iab,jbc->jiac', A_reg, C_s)                               # (K, k+1, d, d)
    pos = (s * (np.arange(K)[:, None] + 1) + np.arange(k + 1)[None, :]).reshape(-1)
    A_full = A_full.at[jnp.asarray(pos)].add(-prods.reshape(-1, d, d))
    return -A_full[1:]


def _sx_unpack(x, p, q, P, Q, sx, d, d_x):
    """Flat state -> (M_phi (p,d,d), M_phiS (P,d,d), M_theta (q,d,d), M_thetaS (Q,d,d), B (sx,d,d_x))."""
    sizes = [p * d * d, P * d * d, q * d * d, Q * d * d, sx * d * d_x]
    o = np.cumsum([0] + sizes)
    return (x[o[0]:o[1]].reshape(p, d, d), x[o[1]:o[2]].reshape(P, d, d),
            x[o[2]:o[3]].reshape(q, d, d), x[o[3]:o[4]].reshape(Q, d, d),
            x[o[4]:o[5]].reshape(sx, d, d_x))


def _sx_pi_from_state(x, p, q, P, Q, s, sx, m, d, d_x):
    """Flat state -> (Pi_yy (m,d,d), Pi_yx (m,d,d_x)) for the general seasonal VARMAX.
    The state x is the UNCONSTRAINED psi; the K_B squash here (and in _kb_pen) is the single
    place psi becomes the ball-valued PAR parameter, so every consumer of a saved x is consistent."""
    Mp, MPs, Mt, MTs, B = _sx_unpack(_kb_squash(x), p, q, P, Q, sx, d, d_x)
    Phi = _seasonal_coeffs(_sx_par(Mp, p), _sx_par(MPs, P), p, P, d, s)           # dense regular x seasonal AR
    Theta = _seasonal_coeffs(_sx_par(Mt, q), _sx_par(MTs, Q), q, Q, d, s)         # dense regular x seasonal MA
    Pi_yy = compute_Pi_yy_from_phi(Phi, Theta, m)
    Pi_yx = (compute_Pi_yx_all(B, Theta, Pi_yy, m, sx) if d_x > 0 else jnp.zeros((m, d, d_x)))
    return Pi_yy, Pi_yx


def _sx_groups(p, q, P, Q, sx, d, d_x, pin_lag1=True, phi1_var=4.0, th1_var=4.0):
    """Ridge CV-group masks over the flat state.  Groups: {phi,theta}_{diag,off} (regular),
    {phi_s,theta_s}_{diag,off} (seasonal), B_{direct,indirect} (exo).  pin_lag1 carves the REGULAR
    Phi_1/Theta_1 own-diagonals into `base` at fixed var phi1_var/th1_var (near-unit-root persistence).
    Returns (groups{name->bool mask (Dn,)}, Dn, base (Dn,) fixed variances)."""
    n = [p * d * d, P * d * d, q * d * d, Q * d * d, sx * d * d_x]; o = np.cumsum([0] + n); Dn = int(o[-1])
    eye = np.eye(d, dtype=bool); g = {}

    def _factor(k, seg, diag_name, off_name):                # diag/off masks for a (k,d,d) factor segment
        if k == 0:
            return
        blk = np.broadcast_to(eye, (k, d, d))
        dd = np.zeros(Dn, bool); dd[o[seg]:o[seg + 1]] = blk.reshape(-1); g[diag_name] = dd
        oo = np.zeros(Dn, bool); oo[o[seg]:o[seg + 1]] = (~blk).reshape(-1); g[off_name] = oo

    _factor(p, 0, 'phi_diag', 'phi_off'); _factor(P, 1, 'phi_s_diag', 'phi_s_off')
    _factor(q, 2, 'theta_diag', 'theta_off'); _factor(Q, 3, 'theta_s_diag', 'theta_s_off')
    base = np.zeros(Dn)
    if d_x > 0 and sx > 0:
        dm = np.eye(d, d_x, dtype=bool); blkb = np.broadcast_to(dm[None], (sx, d, d_x))
        bd = np.zeros(Dn, bool); bd[o[4]:o[5]] = blkb.reshape(-1); g['B_direct'] = bd
        bi = np.zeros(Dn, bool); bi[o[4]:o[5]] = (~blkb).reshape(-1); g['B_indirect'] = bi
    if pin_lag1:                                             # carve regular lag-1 own-diag -> fixed var
        if p > 0:
            pb = np.zeros((p, d, d), bool); pb[0] = eye
            phi1 = np.zeros(Dn, bool); phi1[o[0]:o[1]] = pb.reshape(-1)
            base[phi1] = phi1_var; g['phi_diag'] = g['phi_diag'] & ~phi1
        if q > 0:
            tb = np.zeros((q, d, d), bool); tb[0] = eye
            th1 = np.zeros(Dn, bool); th1[o[2]:o[3]] = tb.reshape(-1)
            base[th1] = th1_var; g['theta_diag'] = g['theta_diag'] & ~th1
    g = {k: v for k, v in g.items() if int(v.sum()) > 0}
    cov = (base > 0).astype(int)
    for v in g.values():
        cov += v.astype(int)
    assert (cov == 1).all(), "groups + pinned coords must partition the state exactly once"
    return g, Dn, base


def _sx_vvec(sigma, groups, Dn, base):
    """Per-group variance dict -> per-coordinate variance vector (pinned `base` first, groups fill rest)."""
    vvec = np.array(base, dtype=float)
    for k, msk in groups.items():
        vvec[msk] = sigma[k]
    assert (vvec > 0).all()
    return vvec


def _sx_window_stats(Z, X, m, window, d, d_x):
    """Parseval sufficient stats for one window (VARMA or VARMAX) -> 12-tuple consumed by _sx cores."""
    N = window - m
    idx = jnp.arange(N)[None, :] + (m - 1 - jnp.arange(m))[:, None]
    Zw = jnp.asarray(Z)[:window]; tgt = Zw[m:]
    S0 = tgt.T @ tgt
    S1_yy = jnp.einsum('jta,tb->jab', Zw[idx], tgt)
    pd = compute_parseval_precompute(Zw, m, None if d_x == 0 else jnp.asarray(np.asarray(X)[:window]))
    CTyy, Yh, Yt = pd['C_T_yy'], pd['Y_head'], pd['Y_tail']
    if d_x > 0:
        Xw = jnp.asarray(np.asarray(X)[:window])
        S1_xy = jnp.einsum('jta,tb->jab', Xw[idx], tgt)
        CTxx, Xh, Xt, Cyp, Cyn = pd['C_T_xx'], pd['X_head'], pd['X_tail'], pd['C_yx_pos'], pd['C_yx_neg']
    else:
        S1_xy = jnp.zeros((m, 0, d)); CTxx = jnp.zeros((m, 0, 0)); Xh = jnp.zeros((m - 1, 0))
        Xt = jnp.zeros((m, 0)); Cyp = jnp.zeros((m, d, 0)); Cyn = jnp.zeros((m - 1, d, 0))
    return (S0, S1_yy, S1_xy, CTyy, Yh, Yt, CTxx, Xh, Xt, Cyp, Cyn, jnp.asarray(float(N)))


def _sx_nll(x, p, q, P, Q, s, sx, m, d, d_x, method,
            S0, S1_yy, S1_xy, C_T_yy, Y_head, Y_tail, C_T_xx, X_head, X_tail, C_yx_pos, C_yx_neg, N,
            Psi_0, nu_0):
    """Data NLL: rls = 0.5 tr(R) (Sigma=I) ; jmap = ((nu_0+N)/2) log|Psi_0+R| (Sigma marginalized, IW)."""
    Pi_yy, Pi_yx = _sx_pi_from_state(x, p, q, P, Q, s, sx, m, d, d_x)
    if d_x > 0:
        R = compute_R_varmax_parseval(Pi_yy, S0, S1_yy, C_T_yy, Y_head, Y_tail,
                                      Pi_yx, S1_xy, C_T_xx, X_head, X_tail, C_yx_pos, C_yx_neg)
    else:
        R = compute_R_varmax_parseval(Pi_yy, S0, S1_yy, C_T_yy, Y_head, Y_tail)
    if method == 'rls':
        return 0.5 * jnp.trace(R)
    Psi = Psi_0 + R; Psi = (Psi + Psi.T) / 2.0 + 1e-10 * jnp.eye(d)
    return ((nu_0 + N) / 2.0) * stable_log_det_pd(Psi)


@functools.partial(jax.jit, static_argnums=tuple(range(10)))
def _sx_map_hess_rows(p, q, P, Q, s, sx, m, d, d_x, method, x_at, E, *stats_pri_v):
    """Rows E of the EXACT Hessian of the penalized MAP objective at x_at (jvp-of-grad)."""
    *stats, Psi_0, nu_0, vvec = stats_pri_v
    loss = lambda st: (_sx_nll(st, p, q, P, Q, s, sx, m, d, d_x, method, *stats, Psi_0, nu_0)
                       + _kb_pen(st, vvec))
    gL = jax.grad(loss)
    return jax.vmap(lambda e: jax.jvp(gL, (x_at,), (e,))[1])(E)


def map_precond(p, q, P, Q, s, sx, m, d, d_x, method, x_at, stats_pri_v, cap_ratio=1e-3, chunk=512):
    """PURE PRECONDITIONER for the MAP objective: P = H_capped^{-1/2} from the exact Hessian at
    x_at (eigenvalues floored at cap_ratio*||H||, so cond(P'HP) <= 1/cap_ratio and P is SPD even
    where H is indefinite).  Optimizing f(P u) leaves every objective VALUE unchanged -- it is a
    linear change of optimization coordinates only, not a change of prior or likelihood.
    Returns (P, P^{-1}, diag)."""
    Dn = int(np.asarray(x_at).shape[0]); rows = []
    for start in range(0, Dn, chunk):
        k = min(chunk, Dn - start)
        E = np.zeros((chunk, Dn)); E[np.arange(k), start + np.arange(k)] = 1.0
        r = _sx_map_hess_rows(p, q, P, Q, s, sx, m, d, d_x, method, x_at, jnp.asarray(E), *stats_pri_v)
        rows.append(np.asarray(r)[:k])
    Hf = np.concatenate(rows); Hf = 0.5 * (Hf + Hf.T)
    w, U = np.linalg.eigh(Hf)
    Hn = float(np.abs(w).max()); wc = np.maximum(w, cap_ratio * Hn)
    return ((U * (wc ** -0.5)) @ U.T, (U * (wc ** 0.5)) @ U.T,
            dict(Hnorm=Hn, cond=float(wc.max() / wc.min()), n_neg=int((w < 0).sum()), Dn=Dn))


def sigma_precond_factors(Sigma):
    """(Lw, Lwi) for the Sigma preconditioner: L = chol(Sigma) normalized by its average scale, so
    the transform captures the ANISOTROPY of Sigma without also rescaling the overall step size
    (which would interact with the fixed ridge variances)."""
    S = np.asarray(Sigma, float); d = S.shape[0]
    L = np.linalg.cholesky(S); sc = float(np.trace(S) / d) ** 0.5
    return jnp.asarray(L / sc), jnp.asarray(np.linalg.inv(L) * sc)


def _blk_apply(Mx, x, ns, widths, d):
    """Left-multiply the OUTPUT (row) index of every coefficient block by Mx: as a linear operator
    on the flat state this is block-diagonal with blocks Mx (x) I, so it is cheap and needs no
    dense Dn x Dn matrix (essential at d=40, where Dn=6400)."""
    parts, o = [], 0
    for n, w in zip(ns, widths):
        if n == 0:
            continue
        parts.append(jnp.einsum('ab,kbc->kac', Mx, x[o:o + n].reshape(-1, d, w)).ravel()); o += n
    return jnp.concatenate(parts)


@functools.partial(jax.jit, static_argnums=tuple(range(12)))
def _sx_map_core_sig(p, q, P, Q, s, sx, m, d, d_x, method, maxiter, maxcor, Lw, Lwi, *stats_pri_v_x0):
    """PURE Sigma-preconditioned MAP fit: optimize f(A u) with A = (L (x) I) acting on each
    coefficient block, L = chol(Sigma-hat) from the RLS fit.  The loss Hessian carries the weight
    Sigma^{-1} (x) S2 (the residual is weighted by Sigma^{-1}), so this A whitens the dominant
    anisotropy.  Objective VALUES, prior and likelihood are unchanged -- coordinates only."""
    from .lbfgs_mt import minimize_lbfgs_mt
    *stats, Psi_0, nu_0, vvec, x0 = stats_pri_v_x0
    ns = (p * d * d, P * d * d, q * d * d, Q * d * d, sx * d * d_x); wd = (d, d, d, d, d_x)
    full = lambda st: (_sx_nll(st, p, q, P, Q, s, sx, m, d, d_x, method, *stats, Psi_0, nu_0)
                       + _kb_pen(st, vvec))
    r = minimize_lbfgs_mt(lambda u: full(_blk_apply(Lw, u, ns, wd, d)),
                          _blk_apply(Lwi, x0, ns, wd, d), maxiter=maxiter, maxcor=maxcor)
    x = _blk_apply(Lw, r.x, ns, wd, d)
    Pi_yy, Pi_yx = _sx_pi_from_state(x, p, q, P, Q, s, sx, m, d, d_x)
    gx = _blk_apply(Lwi.T, r.jac, ns, wd, d)                 # grad back in ORIGINAL coordinates
    return x, r.fun, jnp.max(jnp.abs(gx)), Pi_yy, Pi_yx


@functools.partial(jax.jit, static_argnums=tuple(range(12)))
def _sx_map_core_pre(p, q, P, Q, s, sx, m, d, d_x, method, maxiter, maxcor, Pm, Pi_, *stats_pri_v_x0):
    """_sx_map_core in PRECONDITIONED coordinates x = Pm u (objective values identical)."""
    from .lbfgs_mt import minimize_lbfgs_mt
    *stats, Psi_0, nu_0, vvec, x0 = stats_pri_v_x0
    full = lambda st: (_sx_nll(st, p, q, P, Q, s, sx, m, d, d_x, method, *stats, Psi_0, nu_0)
                       + _kb_pen(st, vvec))
    r = minimize_lbfgs_mt(lambda u: full(Pm @ u), Pi_ @ x0, maxiter=maxiter, maxcor=maxcor)
    x = Pm @ r.x
    Pi_yy, Pi_yx = _sx_pi_from_state(x, p, q, P, Q, s, sx, m, d, d_x)
    return x, r.fun, jnp.max(jnp.abs(Pi_ @ r.jac)), Pi_yy, Pi_yx   # grad in ORIGINAL coordinates


@functools.partial(jax.jit, static_argnums=tuple(range(12)))
def _sx_map_core(p, q, P, Q, s, sx, m, d, d_x, method, maxiter, maxcor, *stats_pri_v_x0):
    """Stable-jit ridge MAP fit for the general seasonal VARMAX (sigma-precond L-BFGS).  Structural
    orders (p..maxcor) STATIC; window stats / prior / vvec / x0 TRACED -> one exe reused across
    rolling windows and grid-CV sigma evaluations.  Returns (x, fun, gnorm, Pi_yy, Pi_yx)."""
    from .lbfgs_mt import minimize_lbfgs_mt
    *stats, Psi_0, nu_0, vvec, x0 = stats_pri_v_x0
    nll = lambda st: _sx_nll(st, p, q, P, Q, s, sx, m, d, d_x, method, *stats, Psi_0, nu_0)
    precond = jnp.sqrt(vvec)
    full = lambda st: nll(st) + _kb_pen(st, vvec)
    r = minimize_lbfgs_mt(lambda u: full(precond * u), x0 / precond, maxiter=maxiter, maxcor=maxcor)
    x = precond * r.x
    Pi_yy, Pi_yx = _sx_pi_from_state(x, p, q, P, Q, s, sx, m, d, d_x)
    return x, r.fun, jnp.max(jnp.abs(r.jac / precond)), Pi_yy, Pi_yx


def seasonal_varmax_map(Z, X, p, q, P, Q, s, sx, m, window, h_max, *, sigma, method='jmap',
                        Psi_0, nu_0, pin_lag1=True, phi1_var=4.0, th1_var=4.0,
                        maxiter=2000, maxcor=100, x0=None, precond_L=None):
    """Single-window ridge MAP fit of the general seasonal VARMAX.  `sigma` = {group: std} (per the
    _sx_groups names; std, not variance).  X=None -> seasonal VARMA; P=Q=0 -> (non-seasonal) VARMAX;
    both -> plain VARMA.  Returns (A_yy (h,m,d,d), A_yx (h,m,d,d_x)|None, info).
    COORDINATES: the state (x0 in, info['x'] out) is the UNCONSTRAINED psi of the K_B squash,
    theta = sigma_B(psi).  Warm-start from a previous fit's info['x'] directly; an init built in
    PAR (theta) coordinates must go through kb_unsquash first (hr_pilot.pilot_x0 already does)."""
    Z = jnp.asarray(Z); d = Z.shape[1]; d_x = 0 if X is None else int(np.asarray(X).shape[1])
    groups, Dn, base = _sx_groups(p, q, P, Q, sx, d, d_x, pin_lag1, phi1_var, th1_var)
    vvec = _sx_vvec({k: float(sigma[k]) ** 2 for k in groups}, groups, Dn, base)
    stats = _sx_window_stats(Z, X, m, window, d, d_x)
    x0 = jnp.zeros(Dn) if x0 is None else jnp.asarray(x0, jnp.float64)
    tail = (*stats, jnp.asarray(Psi_0, jnp.float64), jnp.asarray(float(nu_0)), jnp.asarray(vvec), x0)
    if precond_L is None:
        x, fun, gnorm, Pi_yy, Pi_yx = _sx_map_core(p, q, P, Q, s, sx, m, d, d_x, method,
                                                   maxiter, maxcor, *tail)
    else:                                                    # Sigma-preconditioned (same objective)
        Lw, Lwi = precond_L
        x, fun, gnorm, Pi_yy, Pi_yx = _sx_map_core_sig(p, q, P, Q, s, sx, m, d, d_x, method,
                                                       maxiter, maxcor, Lw, Lwi, *tail)
    A_yy, A_yx = _compute_A_from_Pi_varmax(Pi_yy, Pi_yx, h_max, m, d, d_x)
    theta = np.asarray(_kb_squash(jnp.asarray(x)))           # the K_B-valued PAR parameter
    info = dict(fun=float(fun), gnorm=float(gnorm), x=np.asarray(x), groups=list(groups), d_x=d_x,
                theta_norm=float(np.linalg.norm(theta)),     # check |theta| << B: fits stay interior
                kb_radius=(0.0 if _KB_RADIUS is None else _KB_RADIUS),
                spr_cap=(0.0 if _SPR_CAP is None else _SPR_CAP))
    return np.asarray(A_yy), (np.asarray(A_yx) if d_x > 0 else None), info


# -------------------------------------------------------------------------------------------------- #
#  Ridge-sigma SELECTION does not live here: it is grid_cv.grid_select (dyadic sigma_off grid scored   #
#  by the out-of-sample h=1 PLL below).  The Nelder-Mead selector that occupied this slot was retired  #
#  2026-07-27 -> Archive/nm_cv_retired_20260728/seasonal_varmax_nmcv.py.  _sx_val_pll stays here       #
#  because it is the CRITERION, shared by whatever search sits on top of it.                           #
# -------------------------------------------------------------------------------------------------- #

@functools.partial(jax.jit, static_argnums=tuple(range(9)))
def _sx_resid_cov(p, q, P, Q, s, sx, m, d, d_x, *stats_pi):
    """Training innovation covariance Sigma_hat = R/N (the 1-step predictive cov for the PLL score)."""
    *stats, Pyy, Pyx = stats_pi
    if d_x > 0:
        R = compute_R_varmax_parseval(Pyy, stats[0], stats[1], stats[3], stats[4], stats[5],
                                      Pyx, stats[2], stats[6], stats[7], stats[8], stats[9], stats[10])
    else:
        R = compute_R_varmax_parseval(Pyy, stats[0], stats[1], stats[3], stats[4], stats[5])
    return (R + R.T) / (2.0 * stats[11])


@jax.jit
def _sx_val_pll(A1, Sigma, Zlag, Ztgt):
    """z-space h=1 PLL on validation origins: logdet(Sigma) + mean_o e_o^T Sigma^{-1} e_o, with
    e_o = A1 . z[o-0:m] - z[o+1].  (jnp slogdet + solve; same value as the numpy pll_val.)"""
    e = jnp.einsum('jab,ojb->oa', A1, Zlag) - Ztgt
    return jnp.linalg.slogdet(Sigma)[1] + jnp.mean(jnp.sum(e * jnp.linalg.solve(Sigma, e.T).T, axis=1))
