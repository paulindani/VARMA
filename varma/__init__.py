"""varma: scalable estimation of (seasonal) VARMA/VARMAX models.

Reference implementation for "Scalable estimation of VARMA models" (Paulin and Elvira).
The estimation core lives in `varma.core`; `grid_cv` selects the ridge scale by out-of-sample
predictive log-likelihood; `hr_pilot` builds the Hannan-Rissanen initializer; `dm_report` /
`forecast_tests` produce the Diebold-Mariano tables; `baselines` holds the VAR(X) / Bayesian
VAR(X) reference models; `synth_dgp` is the synthetic generator with its exact oracle.
"""
from . import core, grid_cv, hr_pilot, pll_cv, dm_report, forecast_tests, synth_dgp, lbfgs_mt, baselines
from .core import (
    seasonal_varmax_map,
    compute_parseval_precompute, compute_parseval_bundle, update_parseval_bundle,
    normalize_parseval_bundle,
    compute_Pi_yy_from_phi, compute_Pi_yx_all, compute_R_varmax_parseval,
    aeff_from_phi_theta, eval_original_scale_mse, residual_scatter, sigma_capped, whiten,
    set_spr_cap, set_kb_radius, kb_unsquash, SPR_CAP_DEFAULT,
)

__version__ = "0.1.0"

__all__ = [
    "core", "grid_cv", "hr_pilot", "pll_cv", "dm_report", "forecast_tests", "synth_dgp",
    "lbfgs_mt", "baselines",
    "seasonal_varmax_map",
    "compute_parseval_precompute", "compute_parseval_bundle", "update_parseval_bundle",
    "normalize_parseval_bundle",
    "compute_Pi_yy_from_phi", "compute_Pi_yx_all", "compute_R_varmax_parseval",
    "aeff_from_phi_theta", "eval_original_scale_mse", "residual_scatter", "sigma_capped", "whiten",
    "set_spr_cap", "set_kb_radius", "kb_unsquash", "SPR_CAP_DEFAULT",
]
