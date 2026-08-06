"""VARX (ridge OLS) and BVARX (Bayesian) — VAR(p) with an exogenous block, mirroring var_baseline /
bayes_var but augmenting the design with X (contemporaneous + x_lags lags).

VARX:  y_t = Sum_{i=1}^p Phi_i y_{t-i} + Sum_{l=0}^{x_lags} B_l x_{t-l} + e_t,  Sigma=I,
       per-equation generalized ridge: own-lag Phi penalized 1/var_diag, cross 1/var_off, exo 1/var_x.
BVARX: same design, Gaussian coefficient posterior B|Sigma (Sigma plug-in refined), model-averaged.
X=None (or dx=0) reduces both to plain VAR / BVAR.  Forecast conditions on the (known) future x.
"""
import numpy as np, jax, jax.numpy as jnp
from functools import partial
from . import bayes as BV


@partial(jax.jit, static_argnums=(2, 3))
def _varx_ridge(Yw, Xw, p, x_lags, var_diag, var_off, var_x):
    """Ridge VARX(p) on a window. Returns Phi (p,d,d) [Phi[l]=Phi_{l+1}], Bx (sx,d,dx) [Bx[0]=contemp]."""
    N, d = Yw.shape; dx = Xw.shape[1]; sx = 1 + x_lags; p0 = max(p, x_lags)
    t = p0 + jnp.arange(N - p0)
    Ylag = jnp.concatenate([Yw[t - 1 - l] for l in range(p)], axis=1)        # (Nint, p*d)
    Xcur = (jnp.concatenate([Xw[t - l] for l in range(sx)], axis=1)
            if dx > 0 else jnp.zeros((t.shape[0], 0), Yw.dtype))             # (Nint, sx*dx)
    Xdes = jnp.concatenate([Ylag, Xcur], axis=1); Yt = Yw[t]
    XtX = Xdes.T @ Xdes; XtY = Xdes.T @ Yt
    rs = jnp.tile(jnp.arange(d), p)
    pen_x = jnp.full(sx * dx, 1.0 / var_x)

    def solve_eq(a):
        pen = jnp.concatenate([jnp.where(rs == a, 1.0 / var_diag, 1.0 / var_off), pen_x]).astype(Yw.dtype)
        return jnp.linalg.solve(XtX + jnp.diag(pen), XtY[:, a])
    Ball = jax.vmap(solve_eq)(jnp.arange(d)).T                               # (p*d+sx*dx, d)
    Phi = Ball[:p * d].reshape(p, d, d).transpose(0, 2, 1)
    Bx = Ball[p * d:].reshape(sx, dx, d).transpose(0, 2, 1) if dx > 0 else jnp.zeros((sx, d, 0))
    return Phi, Bx


def varx_fit(Yw, Xw, p, x_lags, var_diag, var_off, var_x):
    Xw = jnp.zeros((Yw.shape[0], 0)) if Xw is None else jnp.asarray(Xw)
    Phi, Bx = _varx_ridge(jnp.asarray(Yw), Xw, p, x_lags,
                          float(var_diag), float(var_off), float(var_x))
    return np.asarray(Phi), np.asarray(Bx)


def _design(Y, X, p, x_lags):
    N, d = Y.shape; dx = 0 if X is None else X.shape[1]; sx = 1 + x_lags; p0 = max(p, x_lags)
    t = np.arange(p0, N)
    Ylag = np.concatenate([Y[t - 1 - l] for l in range(p)], axis=1)
    cols = [Ylag] + ([np.concatenate([X[t - l] for l in range(sx)], axis=1)] if dx > 0 else [])
    return np.concatenate(cols, axis=1), Y[t]


def bvarx_fit(Y, X, p, x_lags, var_diag, var_off, var_x, n_samples=150, seed=0, n_iter_sigma=4):
    """Bayesian VARX: Gaussian B|Sigma posterior (Sigma plug-in refined). Returns B_samples (S,d,k)."""
    Y = np.asarray(Y, float); X = None if X is None else np.asarray(X, float)
    Xdes, Yt = _design(Y, X, p, x_lags); n, d = Yt.shape; dx = 0 if X is None else X.shape[1]
    v = np.full((d, Xdes.shape[1]), float(var_off))
    for a in range(d):
        for l in range(p):
            v[a, l * d + a] = float(var_diag)                                # own-lag
    if dx > 0:
        v[:, p * d:] = float(var_x)                                          # exogenous block
    Sigma = np.eye(d)
    for _ in range(n_iter_sigma):
        Bhat, L = BV.coef_posterior(Xdes, Yt, Sigma, v); E = Yt - Xdes @ Bhat.T
        Sigma = (E.T @ E) / n + 1e-6 * np.eye(d)
    Bhat, L = BV.coef_posterior(Xdes, Yt, Sigma, v)
    return BV.sample_coef(Bhat, L, n_samples, np.random.default_rng(seed))    # (S,d,k)



