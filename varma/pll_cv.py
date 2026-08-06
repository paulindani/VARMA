"""Shared out-of-sample predictive-log-likelihood CV utilities -- the PLL *criterion*, used by every
orchestrator so that all methods (VARMA/VARMAX, VAR, VARX/BVARX, bigtime, comp ARMA) are selected on
one and the same score.  The two naive baselines are exempt.

Renamed from nm_pll_cv.py on 2026-07-27: the Nelder-Mead search this module was named after is gone
(-> Archive/nm_cv_retired_20260728/), but the CRITERION it scores with is unchanged and is the
standing CV rule.  Selection over the ridge sigma now happens on a dyadic grid in grid_cv.py.

Convention: a model's CV fit (on Z[:cvf]) yields (a) a 1-step forecaster fc1(o) over the validation
origins and (b) a training innovation covariance Sigma_hat.  pll_h1 scores it as the mean per-origin
Gaussian predictive negative-log-likelihood at h=1, marginal over the per-origin VALID channels.
"""
import numpy as np


def pll_h1(fc1, Sigma, origins, VALID, Z):
    """Mean per-origin h=1 predictive NLL: mean_o [ logdet Sigma_vv + e_o^T Sigma_vv^{-1} e_o ] over the
    valid channels v=VALID[o+1].  fc1(o) -> 1-step forecast vector (d,).  Lower is better (minimize)."""
    S = np.asarray(Sigma); tot = 0.0; n = 0
    for o in origins:
        v = VALID[o + 1]
        if not v.any():
            continue
        e = (np.asarray(fc1(o)) - Z[o + 1])[v]
        Sv = S[np.ix_(v, v)]
        tot += float(np.linalg.slogdet(Sv)[1] + e @ np.linalg.solve(Sv, e)); n += 1
    return tot / max(n, 1)


def emp_sigma(resid, ridge=1e-6):
    """Empirical innovation covariance Sigma_hat = R^T R / N from a (N x d) training-residual matrix
    (one-step in-sample residuals on the CV-train window), symmetrized + tiny ridge for invertibility."""
    R = np.asarray(resid); R = R[np.isfinite(R).all(1)]
    N = max(R.shape[0], 1); S = (R.T @ R) / N
    S = (S + S.T) / 2.0 + ridge * np.eye(S.shape[0])
    return S


def pll_aeff_h1(A_eff, Z, p, tr_lo, tr_hi, origins, VALID):
    """Out-of-sample h=1 PLL for an iterated-VAR predictor A_eff (h_max, p, d, d) in the standard
    einsum('jab,jb->a', A_eff[0], Z[o-arange(p)]) convention (the var/varcv/arind/bvar baselines).
    Sigma_hat = empirical innovation covariance from the 1-step residuals on the CV-train window
    [tr_lo, tr_hi); score = mean per-origin Gaussian predictive NLL over `origins` (marginal over valid
    channels).  Lower is better -- mirrors the VARMA/VARMAX PLL so all methods share one criterion."""
    A1 = np.asarray(A_eff)[0]; Zn = np.asarray(Z); lag = np.arange(p)
    R = np.asarray([Zn[t] - np.einsum('jab,jb->a', A1, Zn[t - 1 - lag]) for t in range(tr_lo + p, tr_hi)])
    Sigma = emp_sigma(R)
    return pll_h1(lambda o: np.einsum('jab,jb->a', A1, Zn[o - lag]), Sigma, origins, VALID, Zn)

# This module stays host-NumPy: it scores only the plug-in (rls/jmap/VAR/bigtime) PLL.
