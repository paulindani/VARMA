"""bigtime sparse VAR + sparse VARMA (units-only) for the SG/Beijing orchestrators, with the lag (and the
VARMA (p,q)) plus the lambda selected by out-of-sample z-space PLL.  Reuses beijing_o3_bigtime.R to dump
the sparseVAR / sparseVARMA lambda PATHS on the W0 cv-train + full-train; Python builds A_eff (VAR ->
iterate the 1-step coefs; VARMA -> VAR(inf) inversion Theta(L)^-1 Phi(L) truncated at M_TRUNC, then
iterate), PLL-selects, and returns the full-W0 A_eff for each variant.  bigtime is a heavy external fit,
so it is fit ONCE on W0 and the caller rolls the forecast frozen (eval original-scale)."""
import os, shutil, subprocess, tempfile, numpy as np
import jax.numpy as jnp
from varma import core as V; from varma import pll_cv as PLL

HERE = os.path.dirname(os.path.abspath(__file__))
RSCRIPT = os.environ.get('RSCRIPT') or shutil.which('Rscript') or 'Rscript'   # resolved, not assumed
RFILE = os.path.join(HERE, 'beijing_o3_bigtime.R')
VAR_LAGS = [int(x) for x in os.environ.get('BT_VAR_LAGS', '24,48,96').split(',')]
# sparseVARMA HLag penalty requires VARMAp,VARMAq >= 2, so the (p,q) CV grid uses q>=2 (matches the O3 setup)
BT_PQ = [tuple(int(v) for v in s.split(',')) for s in os.environ.get('BT_PQ', '24,2|48,2').split('|')]
BT_VARP = int(os.environ.get('BT_VARP', '24'))
M_TRUNC = int(os.environ.get('BT_MTRUNC', '200'))
BT_DIR = os.environ.get('BT_DIR') or os.path.join(
    os.environ.get('SCRATCH', tempfile.gettempdir()), f'bt_units_{os.getpid()}')
# PER-PROCESS by default.  A single shared scratch dir let concurrently-running experiments
# (Beijing + Singapore) overwrite each other's z.csv / meta.txt / var*.csv, so one would read
# the other's fitted coefficients against its own data -- silent cross-contamination, no error.


def _load_path(f, k):                                         # stacked (nlam*k x k*lag) -> (nlam, k, k*lag)
    Mr = np.loadtxt(f, delimiter=','); Mr = Mr.reshape(1, -1) if Mr.ndim == 1 else Mr
    return Mr.reshape(Mr.shape[0] // k, k, -1)


def _var_B(Phi, k):                                           # (k, k*p) -> (p, k, k): coef on y_{t-1-i}
    p = Phi.shape[1] // k
    return np.stack([Phi[:, i * k:(i + 1) * k] for i in range(p)])


def _varma_B(Phi, Theta, k, m):                              # VAR(inf) 1-step coefs B_1..B_m from VARMA(Phi,Theta)
    vp = Phi.shape[1] // k; vq = Theta.shape[1] // k
    Pm = [Phi[:, i * k:(i + 1) * k] for i in range(vp)]; Tm = [Theta[:, j * k:(j + 1) * k] for j in range(vq)]
    Pi = [np.eye(k)]
    for n in range(1, m + 1):
        s = -(Pm[n - 1] if n <= vp else np.zeros((k, k)))
        for j in range(1, min(n, vq) + 1):
            s = s - Tm[j - 1] @ Pi[n - j]
        Pi.append(s)
    return np.stack([-Pi[n] for n in range(1, m + 1)])        # (m, k, k)


def _aeff(B, k, H):                                           # 1-step coefs B (m,k,k) -> iterated A_eff (H, m, k, k)
    A, _ = V._compute_A_from_Pi_varmax(jnp.asarray(B), jnp.zeros((B.shape[0], k, 0)), H, B.shape[0], k, 0)
    return np.asarray(A)


def fit_bigtime_units(z_w0, valn, H, d, verbose=True):
    """Fit + PLL-select sparseVAR and sparseVARMA on the W0 window z_w0 (local indices).  Returns
    {'bigtime_var': A_eff, 'bigtime_varma': A_eff} (full-W0 fit) + a notes dict."""
    os.makedirs(BT_DIR, exist_ok=True); WIN = z_w0.shape[0]; cvT = WIN - valn
    np.savetxt(f'{BT_DIR}/z.csv', np.asarray(z_w0), delimiter=',', fmt='%.6f')
    open(f'{BT_DIR}/meta.txt', 'w').write(
        f"{WIN};{valn};{','.join(map(str, VAR_LAGS))};{'|'.join(f'{p},{q}' for p, q in BT_PQ)};{BT_VARP}\n")
    r = subprocess.run([RSCRIPT, RFILE, BT_DIR], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError('R bigtime failed: ' + (r.stdout + r.stderr)[-800:])
    vorg = list(range(cvT, WIN - H, 24)); VAL = np.ones((WIN, d), bool); out = {}; notes = {}
    best = None                                              # sparseVAR: lag x lambda
    for p in VAR_LAGS:
        cp = _load_path(f'{BT_DIR}/var{p}_cv.csv', d)
        for li in range(cp.shape[0]):
            A = _aeff(_var_B(cp[li], d), d, H)
            vm = PLL.pll_aeff_h1(A, z_w0, A.shape[1], 0, cvT, vorg, VAL)
            if best is None or vm < best[0]: best = (vm, p, li)
    _, bp, bli = best; fp = _load_path(f'{BT_DIR}/var{bp}_full.csv', d); bli = min(bli, fp.shape[0] - 1)
    out['bigtime_var'] = _aeff(_var_B(fp[bli], d), d, H); notes['bigtime_var'] = f"p={bp} lam={bli}/{fp.shape[0]}"
    best = None                                             # sparseVARMA: (p,q) x lambda  (VAR(inf) inversion)
    for (vp, vq) in BT_PQ:
        pf = f'varma{vp}_{vq}'
        cphi = _load_path(f'{BT_DIR}/{pf}_cv_phi.csv', d); cth = _load_path(f'{BT_DIR}/{pf}_cv_theta.csv', d)
        for li in range(cphi.shape[0]):
            A = _aeff(_varma_B(cphi[li], cth[li], d, M_TRUNC), d, H)
            vm = PLL.pll_aeff_h1(A, z_w0, A.shape[1], 0, cvT, vorg, VAL)
            if best is None or vm < best[0]: best = (vm, vp, vq, li)
    _, bvp, bvq, bli = best; pf = f'varma{bvp}_{bvq}'
    fphi = _load_path(f'{BT_DIR}/{pf}_full_phi.csv', d); fth = _load_path(f'{BT_DIR}/{pf}_full_theta.csv', d)
    bli = min(bli, fphi.shape[0] - 1)
    out['bigtime_varma'] = _aeff(_varma_B(fphi[bli], fth[bli], d, M_TRUNC), d, H)
    notes['bigtime_varma'] = f"(p,q)=({bvp},{bvq}) lam={bli}/{fphi.shape[0]}"
    if verbose:
        print(f"  [bigtime] sparseVAR {notes['bigtime_var']} ; sparseVARMA {notes['bigtime_varma']}", flush=True)
    return out, notes
