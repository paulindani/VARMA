"""Synthetic VARMA(2,2) DGP — direct PAR-space sampling variant.

Replaces the earlier fixed-radius + ID_MIX construction (archived at
`Archive/synth_dgp_idmix_20260611.py`).  Coefficients are drawn DIRECTLY in the
unconstrained PAR/Heaps space:

    M_Φ, M_Θ  ~  N(0, SD²)   with SD = 0.5,    →  PAR map  →  stationary (Φ, Θ)

This gives a wider, more organic spread of dynamics than the old construction
(ρ_Φ ∈ [0.87, 0.96], ρ_Θ ∈ [0.90, 0.93] across seeds) while keeping the process
both PREDICTABLE and REPRESENTABLE in the experimental VAR(m) framework:

  * exact-VARMA oracle MSE (z-score scale) ≈ 0.51, CV ≈ 0.08 over seeds — a
    meaty, non-trivial, reproducible predictability level;
  * with m = 50 the truncated-VAR oracle matches the exact oracle to ~1.00×
    (leakage ρ_Θ^50 ≈ 0.03), so the benchmark's oracle is valid.  (m = 20 would
    leave ~24% leakage and break it — hence M = 50 here.)

Innovations have a random (rotated, log-uniform-eigenvalue) covariance.  Series
are demeaned/standardized before return.

Exports the constants the synthetic runners depend on (P, Q, M, H_MAX, SD) plus
`simulate` and `_fmse`.
"""
import numpy as np

N_TEST = 1000
H_MAX = 8
M = 20              # VAR truncation.  Leakage is 0.9^20 ~ 0.12 at the calibrated DGP's worst spr,
                    # vs 5e-3 at m=50 -- but m is subtracted from the sample (N = window - m), and
                    # the extra 30 observations dominate the leakage: measured at d=10/20, T=200,
                    # m=20 beat m=50 by 11-13% (paired, t=-3.0/-3.6).  At T>=800 the two are level
                    # (t=+0.5), so m=20 is chosen for the small-T cells and is free at large T.
                    # The reported oracle is the EXACT untruncated VARMA, so it is unaffected by m.
P = Q = 2
SD = 0.5            # legacy default (pre-2026-07-26); kept so old scripts still run

# --- DIMENSION-CALIBRATED sampling scales (2026-07-26) -------------------------------------- #
# The PAR-space sampling SD must shrink with d or the persistence grows mechanically: the largest
# singular value of a dense d x d Gaussian matrix grows like 2 s sqrt(d), and the contraction map
# sigma_max(P) = sigma/sqrt(1+sigma^2) then pushes spr -> 1 (the old fixed SD=0.5 gave spr 0.93 at
# d=10 rising to 0.98 at d=40, where the m=50 truncation of the AR(inf) form is invalid).
#   dense : sd_diag = sd_off = DENSE_C / sqrt(d)
#   sparse: sd_diag = SPARSE_A / sqrt(log d)   (NOT 1/sqrt(d): a near-diagonal matrix has no
#           sqrt(d) singular-value growth, only the E[max_i |M_ii|] ~ sqrt(2 log d) order-statistic
#           effect, so the diagonal is damped by sqrt(log d) instead)
#           sd_off  = SPARSE_C / sqrt(d)
# Both hold spr(Phi), spr(Theta) inside [0.80, 0.90] for all 8 seeds at d = 10, 20, 40, so
# rho^m = 0.9^50 ~ 0.005 and the truncation captures >99% of the AR(inf) mass in every cell.
DENSE_C = 0.9
SPARSE_A = 0.9
SPARSE_C = 0.6


def dgp_scales(D, regime='dense'):
    """(sd_diag, sd_off) for the calibrated DGP at dimension D."""
    if regime == 'dense':
        s = DENSE_C / np.sqrt(D)
        return s, s
    if regime == 'sparse':
        return SPARSE_A / np.sqrt(np.log(D)), SPARSE_C / np.sqrt(D)
    raise ValueError(f"regime must be 'dense' or 'sparse', got {regime!r}")


def simulate(D, WIN, seed, sd_diag=None, sd_off=None, regime='dense'):
    """Direct PAR-space VARMA(2,2) with anisotropic sampling: each own-lag DIAGONAL
    entry of M_Φ/M_Θ ~ N(0, sd_diag²) and each OFF-DIAGONAL entry ~ N(0, sd_off²),
    then PAR map → stationary (Φ, Θ).  With sd_diag=sd_off this is the symmetric
    SD=0.5 DGP; a smaller sd_off gives a sparse-off-diagonal (diagonal-dominant)
    regime — e.g. sd_diag≈0.45/sd_off=0.05 is the 0.9/0.1 diagonal-mix equivalent.

    Innovations have a random rotated log-uniform-eigenvalue covariance.  Returns
    standardized z, the test origins, the true (Φ, Θ), the per-series sd, and the
    true innovations a (raw scale, aligned with z) for the exact oracle."""
    import jax
    jax.config.update('jax_enable_x64', True)
    import jax.numpy as jnp
    from . import core as V
    if sd_diag is None or sd_off is None:                     # calibrated scales unless overridden
        sd_diag, sd_off = dgp_scales(D, regime)
    rng = np.random.default_rng(seed)
    _scale = (np.eye(D) * sd_diag + (1.0 - np.eye(D)) * sd_off)[None]    # (1,D,D) per-entry SD
    M_phi = rng.normal(size=(P, D, D)) * _scale
    M_theta = rng.normal(size=(Q, D, D)) * _scale
    Phi = np.asarray(V._par_map(jnp.asarray(M_phi)))
    Theta = np.asarray(V._par_map(jnp.asarray(M_theta)))
    log_eig = rng.uniform(-10.0, 0.0, size=D); eig = np.exp(log_eig)
    G = rng.normal(size=(D, D)); Qo, R = np.linalg.qr(G)
    Qo = Qo * np.sign(np.diag(R))
    chol = np.linalg.cholesky((Qo * eig) @ Qo.T)
    burn = 500; T = WIN + N_TEST + H_MAX + 20
    a = rng.normal(size=(burn + T, D)) @ chol.T
    z = np.zeros((burn + T, D))
    for t in range(burn + T):
        zt = a[t].copy()
        for k in range(1, Q + 1):
            if t - k >= 0: zt = zt - Theta[k - 1] @ a[t - k]
        for j in range(1, P + 1):
            if t - j >= 0: zt = zt + Phi[j - 1] @ z[t - j]
        z[t] = zt
    z = z[burn:]; a = a[burn:]; sd = z.std(0) + 1e-8; z = (z - z.mean(0)) / sd
    return z.astype(np.float64), list(range(WIN, WIN + N_TEST)), Phi, Theta, sd, a


def exact_oracle_fmse(a, Phi, Theta, sd, origins, per_horizon=False):
    """EXACT VARMA h-step forecast-error MSE on the z-score scale — the true
    untruncated oracle.  Mean over h=1..H_MAX, or the length-H_MAX per-horizon
    vector when `per_horizon=True`.  The h-step error of a VARMA(p,q) is
    e_{t+h} = Σ_{l=0}^{h-1} Ψ_l a_{t+h-l}, where Ψ are the (finite, l≤H-1) MA(∞)
    impulse responses of the true model; we evaluate it on the actual innovations.
    No VAR(m) truncation is involved."""
    D = a.shape[1]
    Psi = [np.eye(D)]                                  # Ψ_0 = I
    for l in range(1, H_MAX):                          # Ψ_l = Σ_j Φ_j Ψ_{l-j} − Θ_l
        Pl = np.zeros((D, D))
        for j in range(1, min(l, P) + 1):
            Pl = Pl + Phi[j - 1] @ Psi[l - j]
        if 1 <= l <= Q:
            Pl = Pl - Theta[l - 1]
        Psi.append(Pl)
    org = np.asarray(origins); perh = np.zeros(H_MAX)
    for h in range(1, H_MAX + 1):
        e = np.zeros((len(org), D))
        for l in range(h):
            e = e + a[org + (h - l)] @ Psi[l].T
        perh[h - 1] = np.mean((e / sd[None]) ** 2)
    return perh if per_horizon else float(perh.mean())


def _fmse(Z, A_eff, origins, per_horizon=False, m=None):
    """Forecast MSE on the z-score scale.  Mean over h=1..H_MAX, or the length-H_MAX per-horizon vector
    when `per_horizon=True`.  The VAR truncation (number of lags applied) defaults to `A_eff.shape[1]` --
    i.e. each predictor uses its OWN lag count (50 for the VARMA methods fit at m=M, p for a VAR(p)
    baseline) -- and is overridable via `m` (default M=50 for the synthetic benchmark)."""
    import jax.numpy as jnp
    A = jnp.asarray(A_eff); Zj = jnp.asarray(Z); org = np.asarray(origins)
    mm = int(A.shape[1] if m is None else m)
    ar = org[:, None] - np.arange(mm)[None, :]
    tg = org[:, None] + np.arange(1, H_MAX + 1)[None, :]
    preds = jnp.einsum('hjab,njb->nha', A, Zj[ar])
    perh = np.asarray(jnp.mean((preds - Zj[tg]) ** 2, axis=2)).mean(0)   # (H,): mean over series & origins
    return perh.astype(float) if per_horizon else float(perh.mean())
