"""Bayesian VAR(p) with a Gaussian coefficient prior and an inverse-Wishart prior
on the innovation covariance.

Model (rows are time):   y_t = B [y_{t-1};...;y_{t-p}] + e_t,   e_t ~ N(0, Sigma),
with B = [A_1, ..., A_p] in R^{d x pd}.

Prior:
  * each coefficient is independent Gaussian with variance `var_diag` if it is an
    own-series lag coefficient (A_l[a,a]) and `var_off` otherwise -- the same
    diagonal/off-diagonal split as the ridge VAR baseline;
  * Sigma ~ Inverse-Wishart(Psi0, nu0).

Key fact (the user's question): CONDITIONAL ON SIGMA the coefficient posterior is
exactly Gaussian,
    vec_eq(B) | Sigma, Y ~ N( Lambda^{-1} eta , Lambda^{-1} ),
    Lambda = Sigma^{-1} (x) X'X + diag(1/v),     eta = vec_eq(X'Y Sigma^{-1}),
using the equation-major ordering vec_eq(B) = [row_0(B); row_1(B); ...].  The experiments use the
fixed plug-in path (fit_fixed_sigma: Sigma = residual covariance, refined by a few B/Sigma
fixed-point iterations) and draw i.i.d. coefficient samples from the Gaussian posterior; a full
Gibbs treatment would also draw Sigma | B ~ IW at a per-sweep (dk x dk) cost that scales badly
with d*p, and is not implemented.
"""
import numpy as np


def build_lagmat(Y, p):
    """Return (X, Yt): X[t] = [y_{t-1},...,y_{t-p}] (shape (T-p, p*d)), Yt = y_t."""
    T, d = Y.shape
    X = np.concatenate([Y[p - l:T - l] for l in range(1, p + 1)], axis=1)
    return X, Y[p:]


def prior_var_matrix(d, p, var_diag, var_off):
    """(d, p*d) per-equation prior variances; own-series lag coeffs get var_diag."""
    v = np.full((d, p * d), float(var_off))
    for a in range(d):
        for l in range(p):
            v[a, l * d + a] = float(var_diag)   # A_l[a,a] -- own series, lag l+1
    return v


def coef_posterior(X, Yt, Sigma, v):
    """Gaussian posterior of vec_eq(B) | Sigma.  Returns (Bhat (d,pd), L) where L is
    the lower-Cholesky factor of the posterior precision Lambda (so Cov = (L L')^{-1})."""
    n, k = X.shape
    d = Yt.shape[1]
    XtX = X.T @ X
    Si = np.linalg.inv(Sigma)
    Lam = np.kron(Si, XtX) + np.diag(1.0 / v.reshape(-1))        # (dk, dk), eq-major
    eta = (X.T @ Yt @ Si).T.reshape(-1)                          # block a = (X'Y Si)[:,a]
    L = np.linalg.cholesky(Lam)
    bhat = np.linalg.solve(Lam, eta)
    return bhat.reshape(d, k), L


def sample_coef(Bhat, L, n_samples, rng):
    """Draw n_samples of B ~ N(Bhat, (L L')^{-1}); returns (n_samples, d, pd)."""
    d, k = Bhat.shape
    z = rng.standard_normal((d * k, n_samples))
    u = np.linalg.solve(L.T, z)                                  # Cov(u) = (L L')^{-1}
    B = Bhat.reshape(-1)[:, None] + u
    return np.moveaxis(B, 0, 1).reshape(n_samples, d, k)



def fit_fixed_sigma(Y, p, var_diag, var_off, Sigma=None, n_iter=5):
    """Posterior of B with a plug-in Sigma (refined by a few B/Sigma fixed-point
    iterations).  Returns (Bhat, L, Sigma) -- B | Sigma is exactly N(Bhat,(LL')^{-1})."""
    X, Yt = build_lagmat(Y, p)
    n, d = Yt.shape
    v = prior_var_matrix(d, p, var_diag, var_off)
    if Sigma is None:
        Sigma = np.eye(d)
    for _ in range(n_iter):
        Bhat, L = coef_posterior(X, Yt, Sigma, v)
        E = Yt - X @ Bhat.T
        Sigma = (E.T @ E) / n + 1e-6 * np.eye(d)
    Bhat, L = coef_posterior(X, Yt, Sigma, v)
    return Bhat, L, Sigma


def forecast(B, hist, h):
    """h-step-ahead point forecast from coefficient matrix B (d,pd).
    hist = [y_{t}, y_{t-1}, ..., y_{t-p+1}] as (p, d).  Returns (h, d)."""
    d = B.shape[0]
    p = B.shape[1] // d
    A = [B[:, l * d:(l + 1) * d] for l in range(p)]             # A[l] multiplies y_{t-l}
    buf = list(hist)                                            # buf[0] = most recent
    out = np.empty((h, d))
    for step in range(h):
        yn = sum(A[l] @ buf[l] for l in range(p))
        out[step] = yn
        buf = [yn] + buf[:-1]
    return out


def forecast_mean_over_samples(B_samples, hist, h):
    """Model-averaged (posterior-mean) h-step point forecast: per-sample recursion,
    averaged over the coefficient draws -- vectorized over samples.  Returns (h, d).
    For h>=2 this differs from forecast(mean(B)) because the recursion is nonlinear
    in B; the gap is exactly the parameter-uncertainty contribution that a full posterior's
    posterior-mean VARMA forecast also carries."""
    S, d, k = B_samples.shape
    p = k // d
    A = np.stack([B_samples[:, :, l * d:(l + 1) * d] for l in range(p)], axis=1)  # (S,p,d,d)
    buf = np.broadcast_to(np.asarray(hist, dtype=float), (S, p, d)).copy()         # (S,p,d)
    out = np.empty((h, d))
    for step in range(h):
        yn = np.einsum('spij,spj->si', A, buf)                                     # (S,d)
        out[step] = yn.mean(0)
        buf = np.concatenate([yn[:, None, :], buf[:, :-1, :]], axis=1)
    return out




