"""Plain VAR(p) baselines: per-window ridge-OLS fit + iterated multi-step
forecast coefficients via the companion form.

Returns the SAME (h_max, p, d, d) A_eff convention as the VARMA fits — the
h-step forecast is  ŷ_{t+h} = Σ_{j=0}^{p-1} A[h-1, j] · y_{t-j} — so a VAR(p)
baseline evaluates through `varmax.eval_original_scale_mse` with M = p.

Used as non-parsimonious baselines (long unrestricted VARs) against VARMA(p,q).
"""
import numpy as np
import jax
import jax.numpy as jnp
from functools import partial


@partial(jax.jit, static_argnums=(1, 2))
def _var_window_aeff(Yw, p, h_max, ridge):
    """Ridge-OLS VAR(p) on a window Yw (window, d) → forecast coeffs (h_max, p, d, d)."""
    N, d = Yw.shape
    dt = Yw.dtype
    Nint = N - p
    t = p + jnp.arange(Nint)
    lag_times = t[:, None] - 1 - jnp.arange(p)[None, :]          # (Nint, p): t-1 .. t-p
    X = Yw[lag_times].reshape(Nint, p * d)                       # (Nint, p*d)
    Yt = Yw[t]                                                   # (Nint, d)
    XtX = X.T @ X + ridge * jnp.eye(p * d, dtype=dt)
    B = jnp.linalg.solve(XtX, X.T @ Yt)                         # (p*d, d)
    Phi = B.reshape(p, d, d).transpose(0, 2, 1)                 # Phi[l] = Φ_{l+1} (d, d)

    # companion matrix C (pd × pd): top block-row = [Φ_1 … Φ_p], sub-diagonal I
    C = jnp.zeros((p * d, p * d), dtype=dt)
    C = C.at[:d].set(Phi.transpose(1, 0, 2).reshape(d, p * d))
    if p > 1:
        C = C.at[d:, :-d].set(jnp.eye((p - 1) * d, dtype=dt))

    # first block-row of C^(h+1):  r_1 = C[:d];  r_{h+1} = r_h @ C   (cheap: d×pd @ pd×pd)
    r1 = C[:d]

    def step(r, _):
        return r @ C, r                                         # carry r@C ; emit current r

    _, rows = jax.lax.scan(step, r1, None, length=h_max)        # rows[h] = first row of C^(h+1)
    A = rows.reshape(h_max, d, p, d).transpose(0, 2, 1, 3)      # (h_max, p, d, d)
    return A


@partial(jax.jit, static_argnums=(1, 2))
def _var_window_aeff_ridge(Yw, p, h_max, var_diag, var_off):
    """VAR(p) with a Gaussian prior on the coefficients: N(0,var_diag) on the
    OWN-series (diagonal) lag coeffs Φ_l[a,a], N(0,var_off) on the CROSS-series
    (off-diagonal) coeffs Φ_l[a,b≠a].  MAP = generalized ridge, solved per
    equation: B[:,a] = (X'X + diag(pen_a))⁻¹ X'Y[:,a], pen_a[r]=1/var_diag on the
    own-series rows (col r ≡ series a), else 1/var_off.  (σ²=1, standardized data.)
    Returns forecast coeffs A (h_max, p, d, d) — same convention as the OLS path.
    """
    N, d = Yw.shape; dt = Yw.dtype; Nint = N - p
    t = p + jnp.arange(Nint)
    lag_times = t[:, None] - 1 - jnp.arange(p)[None, :]
    X = Yw[lag_times].reshape(Nint, p * d)         # cols ordered (lag l, series b), b = col % d
    Yt = Yw[t]
    XtX = X.T @ X; XtY = X.T @ Yt                   # (pd,pd), (pd,d)
    row_series = jnp.tile(jnp.arange(d), p)         # (pd,) series index of each regressor row

    def solve_eq(a):                                # equation a: own-series rows → 1/var_diag
        pen = jnp.where(row_series == a, 1.0 / var_diag, 1.0 / var_off).astype(dt)
        return jnp.linalg.solve(XtX + jnp.diag(pen), XtY[:, a])
    B = jax.vmap(solve_eq)(jnp.arange(d)).T         # (pd, d)
    Phi = B.reshape(p, d, d).transpose(0, 2, 1)     # Phi[l] = Φ_{l+1}

    C = jnp.zeros((p * d, p * d), dtype=dt)
    C = C.at[:d].set(Phi.transpose(1, 0, 2).reshape(d, p * d))
    if p > 1:
        C = C.at[d:, :-d].set(jnp.eye((p - 1) * d, dtype=dt))

    def step(r, _):
        return r @ C, r
    _, rows = jax.lax.scan(step, C[:d], None, length=h_max)
    return rows.reshape(h_max, d, p, d).transpose(0, 2, 1, 3)


def rolling_var_ridge_fit(Y, p, *, window_train, stride, n_windows, h_max, start_w,
                          var_diag, var_off, on_window=None, verbose=True):
    """Rolling VAR(p) with separate Gaussian (ridge) penalties on the diagonal /
    off-diagonal coefficient blocks.  Same interface/output as rolling_var_fit."""
    T, d = Y.shape
    if verbose:
        print(f"[VAR-ridge({p})] Gaussian prior var_diag={var_diag:g} var_off={var_off:g}, "
              f"{n_windows} windows, d={d}", flush=True)
    Yj = jnp.asarray(Y); A_list = []
    for k in range(n_windows):
        ss = (start_w + k) * stride
        A = _var_window_aeff_ridge(Yj[ss:ss + window_train], p, h_max,
                                   float(var_diag), float(var_off))
        A_np = np.asarray(jax.block_until_ready(A))
        if on_window is not None:
            on_window(k, A_np)
        else:
            A_list.append(A_np)
    return {'A_eff': (None if on_window is not None else A_list)}


@partial(jax.jit, static_argnums=(1, 2))
def _indep_ar_window_aeff(Yw, p, h_max, ridge):
    """Independent per-series AR(p): each series a is fit on its OWN p lags only
    (ridge-OLS, penalty = `ridge` = 1/prior-var).  Cross-series coefficients are
    identically zero, so every Φ_l is diagonal and the companion-power multi-step
    stays block-diagonal — i.e. d independent univariate AR(p) forecasters.
    Returns A (h_max, p, d, d) with diagonal coeff matrices — SAME convention as
    the VAR paths, so it evaluates through `eval_original_scale_mse` with M = p.
    """
    N, d = Yw.shape; dt = Yw.dtype; Nint = N - p
    t = p + jnp.arange(Nint)
    lag_times = t[:, None] - 1 - jnp.arange(p)[None, :]         # (Nint, p): t-1 .. t-p

    def fit_series(a):                                          # univariate AR(p) on series a's own lags
        Xa = Yw[lag_times, a]                                   # (Nint, p)
        XtX = Xa.T @ Xa + ridge * jnp.eye(p, dtype=dt)
        return jnp.linalg.solve(XtX, Xa.T @ Yw[t, a])          # (p,) own AR coeffs φ_a
    phi = jax.vmap(fit_series)(jnp.arange(d))                   # (d, p): phi[a, l]

    Phi = jnp.zeros((p, d, d), dtype=dt)                        # diagonal blocks: Φ_l[a,a] = phi[a,l]
    Phi = Phi.at[:, jnp.arange(d), jnp.arange(d)].set(phi.T)

    C = jnp.zeros((p * d, p * d), dtype=dt)
    C = C.at[:d].set(Phi.transpose(1, 0, 2).reshape(d, p * d))
    if p > 1:
        C = C.at[d:, :-d].set(jnp.eye((p - 1) * d, dtype=dt))

    def step(r, _):
        return r @ C, r
    _, rows = jax.lax.scan(step, C[:d], None, length=h_max)
    return rows.reshape(h_max, d, p, d).transpose(0, 2, 1, 3)



def rolling_var_fit(Y, p, *, window_train, stride, n_windows, h_max, start_w,
                    ridge=1e-6, on_window=None, verbose=True):
    """Rolling VAR(p) ridge-OLS baseline.

    For each window k: fit on Y[(start_w+k)·stride : +window_train], compute the
    (h_max, p, d, d) forecast coeffs, and call on_window(k, A_k) (A_k is a numpy
    array).  To bound memory (A_k is ~p·d²·h_max), the per-window arrays are NOT
    accumulated when on_window is given.  Falls back to returning a list of A_eff
    if on_window is None.
    """
    T, d = Y.shape
    if verbose:
        print(f"[VAR({p})] ridge-OLS baseline: {n_windows} windows, d={d}, "
              f"regressors/eq={p * d}, ridge={ridge:g}", flush=True)
    Yj = jnp.asarray(Y)
    A_list = []
    for k in range(n_windows):
        ss = (start_w + k) * stride
        A = _var_window_aeff(Yj[ss:ss + window_train], p, h_max, ridge)
        A_np = np.asarray(jax.block_until_ready(A))
        if on_window is not None:
            on_window(k, A_np)
        else:
            A_list.append(A_np)
    return {'A_eff': (None if on_window is not None else A_list)}
