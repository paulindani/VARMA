"""bigtime sparse VAR for the synthetic orchestrator, scored by out-of-sample PLL over the lambda path.
Fits the sparseVAR lambda path on the cv-train z[:WFIT], selects the lambda index by z-space h=1 PLL on
the validation tail (same criterion as every other method), then takes that lambda index (clamped) from
the path fit on the full training window z[:T] and reports oracle-relative per-h MSE on the test origins.
bigtime keeps its native lambda search; only the *selection criterion* is PLL."""
import os, shutil, subprocess, numpy as np
import jax.numpy as jnp
from varma import core as V; from varma import pll_cv as PLL; from varma import synth_dgp as O

HERE = os.path.dirname(os.path.abspath(__file__))
RSCRIPT = (os.environ.get('RSCRIPT') or shutil.which('Rscript')       # resolved, not assumed,
           or '/usr/bin/Rscript')                                     # /usr/bin on the Linux box
RFILE = os.path.join(HERE, 'synth_bigtime_pll.R')
BT_P = int(os.environ.get('BT_P', '8'))                       # sparseVAR max lag (lambda path sparsifies within VAR(p))
DIR = os.environ.get('BT_DIR') or os.path.join(os.environ.get('SCRATCH', '/tmp'), 'synth_btvar')


def _load_phipath(f, k):                                      # stacked (nlam*k x k*p) -> (nlam, k, k*p)
    Mr = np.loadtxt(f, delimiter=','); Mr = Mr.reshape(1, -1) if Mr.ndim == 1 else Mr
    return Mr.reshape(Mr.shape[0] // k, k, -1)


def _phi(Mblk, d):                                            # (k, k*p) -> (p, d, d): block l = coef on y_{t-1-l}
    return np.stack([Mblk[:, l * d:(l + 1) * d] for l in range(Mblk.shape[1] // d)])


def _aeff(Phi, H):                                            # VAR(p) coef (p,d,d) -> iterated A_eff (H, p, d, d)
    p, d, _ = Phi.shape
    A, _ = V._compute_A_from_Pi_varmax(jnp.asarray(Phi), jnp.zeros((p, d, 0)), H, p, d, 0)
    return np.asarray(A)


def _runR(prefix, d=DIR):
    r = subprocess.run([RSCRIPT, RFILE, d, prefix], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError('R sparseVAR failed: ' + (r.stdout + r.stderr)[-600:])


def bigtime_orel(z, torg, orac, WFIT, val_org, VALID, d, H, M, p=BT_P, bt_dir=None):
    """Return per-h oracle-relative MSE for PLL-selected sparse VAR (units-only), no-refit on z[:T].
    bt_dir overrides the working dir (use a per-cell path under mp.Pool to avoid collisions)."""
    DIR_ = bt_dir or DIR; os.makedirs(DIR_, exist_ok=True); T = torg[0]
    np.savetxt(f'{DIR_}/cv.csv', np.asarray(z[:WFIT]), delimiter=',', fmt='%.8f')
    np.savetxt(f'{DIR_}/full.csv', np.asarray(z[:T]), delimiter=',', fmt='%.8f')
    open(f'{DIR_}/meta.txt', 'w').write(f'{p}\n')
    _runR('cv', DIR_); _runR('full', DIR_)
    cv_path = _load_phipath(f'{DIR_}/cv_phi.csv', d)           # (nlam, k, k*p) on cv-train
    full_path = _load_phipath(f'{DIR_}/full_phi.csv', d)       # (nlam, k, k*p) on full train
    best = None                                               # PLL-select lambda on the cv path
    for li in range(cv_path.shape[0]):
        A = _aeff(_phi(cv_path[li], d), H)
        vm = PLL.pll_aeff_h1(A, z, A.shape[1], 0, WFIT, val_org, VALID)
        if best is None or vm < best[0]:
            best = (vm, li)
    bli = min(best[1], full_path.shape[0] - 1)                 # clamp to the full-train path length
    A_full = _aeff(_phi(full_path[bli], d), H)
    return O._fmse(z, A_full, torg, per_horizon=True) / orac
