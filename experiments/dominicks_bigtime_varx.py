"""bigtime sparse VARX on the Dominick's units~price panel (d=5), scored EXACTLY like the other
tab:dominicks rows: standardized-growth (Z-space) MSE on the weekly rolling test, h=1,2,3, with the
hyperparameters chosen by the common W0 h=1 validation-tail CV.

bigtime supports VARX (sparse VAR with exogenous regressors) but not VARMAX.  Its VARX uses only LAGGED
exogenous terms, so we feed the SHIFTED price Xs (Xs[t]=Xe[t+1]) -> bigtime's lag-1 exogenous coefficient
multiplies the contemporaneous (target-week) price, i.e. the "known future prices" used by every other
estimator here.  bigtime returns 1-step (Phi, B) coefficients; we map them onto the existing _hstep_varmax
recursion (Pi_yy<-Phi, Pi_yx<-B over the shifted Xs) and reuse the orchestrator's eval.

Protocol (mirrors orchestrate_dominicks_varmax.py):
  * CV: fit the sparseVARX lambda PATH (selection="none") on the W0 cv-train for each lag p in BT_P (s=p);
        pick (p, lambda-index) by pooled h=1 MSE over the W0 validation origins.
  * Test: weekly rolling refit of the path at the chosen p, using the same lambda index per window.
Run:  python dominicks_bigtime_varx.py
"""
import os, shutil, sys, subprocess, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from orchestrate_dominicks_varmax import _prep, _hstep_varmax, WIN, H_MAX, VAL_FRAC
from varma import pll_cv as PLL

RSCRIPT = (os.environ.get('RSCRIPT') or shutil.which('Rscript')       # resolved, not assumed,
           or '/usr/bin/Rscript')                                     # /usr/bin on the Linux box
RFILE = os.path.join(HERE, 'dominicks_bigtime_varx.R')
P_LIST = [int(x) for x in os.environ.get('BT_P', '2,3,4,8').split(',')]   # CV grid for the (tied) VARX lag p=s (HLag needs p>=2)
DIR = os.environ.get('BT_DIR') or os.path.join(os.environ.get('SCRATCH', '/tmp'), 'dom_btvarx')
OUT = os.environ.get('OUT', 'dominicks_vmx_diff_bigtime_varx_ckpt.npz')


def _load_stack(f, k):                                  # stacked (nl*k x cols) -> (nl, k, cols)
    M = np.loadtxt(f, delimiter=','); M = M.reshape(1, -1) if M.ndim == 1 else M
    return M.reshape(M.shape[0] // k, k, -1)


def _phi(M, d):    return np.stack([M[:, l * d:(l + 1) * d] for l in range(M.shape[1] // d)])      # (p,d,d): block l = coef on y_{t-1-l}
def _B(M, d, dx):  return np.stack([M[:, l * dx:(l + 1) * dx] for l in range(M.shape[1] // dx)])   # (s,d,dx): block l = coef on Xs_{t-1-l}


def _run_R(mode):
    r = subprocess.run([RSCRIPT, RFILE, DIR, mode], capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stdout + '\n' + r.stderr + '\n'); raise RuntimeError(f'R {mode} failed')
    return r.stdout


def run_bigtime():
    """Run the sparseVARX CV + rolling refit on the current PANEL and return (ph, bp, bli).
    Importable by the orchestrator so `bigtime` is a first-class estimator (m-agnostic; uses price exo)."""
    Z, Xe, Xs, VALID, d, foh, NW, T, mu, sg = _prep()
    dx = Xs.shape[1]
    valn = int(round(VAL_FRAC * WIN)); cvf = foh - valn
    cv_origins = list(range(cvf, foh - H_MAX))
    os.makedirs(DIR, exist_ok=True)
    np.savetxt(f'{DIR}/Yfull.csv', np.asarray(Z), delimiter=',', fmt='%.8f')
    np.savetxt(f'{DIR}/Xfull.csv', np.asarray(Xs), delimiter=',', fmt='%.8f')
    t0 = time.time()

    def _score(Pyy, Pyx):                               # out-of-sample h=1 predictive LL (the ONLY criterion)
        m = Pyy.shape[0]
        R = np.asarray([Z[o + 1] - _hstep_varmax(Pyy, Pyx, Z, Xs, o, 1)[0] for o in range(m - 1, cvf - 1)])
        return PLL.pll_h1(lambda o: _hstep_varmax(Pyy, Pyx, Z, Xs, o, 1)[0], PLL.emp_sigma(R), cv_origins, VALID, Z)

    def roll_eval(fc, n_folds=4):                       # rolling per-h MSE over NW test origins (+ per-fold + per-origin)
        SSE = np.zeros(H_MAX); CNT = np.zeros(H_MAX)
        fSSE = np.zeros((n_folds, H_MAX)); fCNT = np.zeros((n_folds, H_MAX))
        OL = np.full((NW, H_MAX), np.nan)              # per-origin mean-over-valid-channel SE (for DM/MCS)
        bnd = np.linspace(0, NW, n_folds + 1).astype(int)
        for k in range(NW):
            o = foh + k; fcv = fc(o, H_MAX)
            fi = min(int(np.searchsorted(bnd, k, side='right')) - 1, n_folds - 1)
            for h in range(H_MAX):
                vmk = VALID[o + 1 + h]; e = (fcv[h] - Z[o + 1 + h])[vmk]
                se = float((e ** 2).sum()); cn = float(vmk.sum())
                SSE[h] += se; CNT[h] += cn; fSSE[fi, h] += se; fCNT[fi, h] += cn
                if cn > 0: OL[k, h] = se / cn
        # EQUAL-WEIGHT per origin, matching orchestrate_dominicks_varmax.roll_eval, the table
        # caption and the DM input.  Returning SSE/CNT here instead pooled over channels, which
        # differs whenever the number of observed categories varies by origin: bigtime's row was
        # then computed on a different metric from every other row (0.6323 vs 0.6230 at h=1).
        return (np.nanmean(OL, axis=0),
                np.array([np.nanmean(OL[bnd[i]:bnd[i + 1]], axis=0) for i in range(n_folds)]), OL)

    # ---- CV: sparseVARX lambda paths on the W0 cv-train (rows 0:cvf == R 1:cvf) ----
    open(f'{DIR}/meta.txt', 'w').write(f"{cvf};{','.join(map(str, P_LIST))}\n")
    print(f"[bigtime_varx] CV paths (p in {P_LIST}) on W0 cv-train (cvf={cvf})...", flush=True)
    print('  ' + _run_R('cvpath').strip().replace('\n', '\n  '), flush=True)
    best = None
    for p in P_LIST:
        phi_path = _load_stack(f'{DIR}/cv_p{p}_phi.csv', d)   # (nlam, d, d*p)
        B_path = _load_stack(f'{DIR}/cv_p{p}_B.csv', d)       # (nlam, d, dx*p)
        for li in range(phi_path.shape[0]):
            Pyy = _phi(phi_path[li], d); Pyx = _B(B_path[li], d, dx)
            vm = _score(Pyy, Pyx)
            if best is None or vm < best[0]: best = (vm, p, li)
    _, bp, bli = best
    print(f"[bigtime_varx] CV(PLL) -> p=s={bp}  lambda_idx={bli}  (val {best[0]:.4f})", flush=True)

    # ---- Test: W0-frozen -- fit the path at (bp, bli) ONCE on the W0 window, forecast every origin frozen ----
    windows = np.array([[1, foh]], dtype=int)          # single W0 training window (R 1-indexed [1, foh] == Z[0:foh])
    np.savetxt(f'{DIR}/windows.csv', windows, delimiter=',', fmt='%d')
    open(f'{DIR}/meta.txt', 'w').write(f"{bp};{bli}\n")
    print("[bigtime_varx] W0-frozen fit (1 window)...", flush=True)
    print('  ' + _run_R('rollfit').strip().replace('\n', '\n  '), flush=True)
    Pyy0 = _phi(_load_stack(f'{DIR}/roll_phi.csv', d)[0], d)       # frozen W0 sparse-VARX coefficients
    Pyx0 = _B(_load_stack(f'{DIR}/roll_B.csv', d)[0], d, dx)
    def fc(o, H):                                       # W0-frozen forecast (no rolling refit)
        return _hstep_varmax(Pyy0, Pyx0, Z, Xs, o, H)
    ph, ph_sl, ol = roll_eval(fc)
    print("\n=== bigtime sparse VARX (units~price, diff, Z-space MSE) ===", flush=True)
    print(f"  p=s={bp} lambda_idx={bli} | h1={ph[0]:.4f}  h2={ph[1]:.4f}  h3={ph[2]:.4f}  ({time.time()-t0:.0f}s)", flush=True)
    return ph, ph_sl, ol, bp, bli


def main():
    ph, ph_sl, ol, bp, bli = run_bigtime()
    np.savez(OUT, est='bigtime_varx', perh=ph, perh_slices=ph_sl, oloss=ol, p=bp, li=bli)
    print(f"  saved {OUT}", flush=True)


if __name__ == '__main__':
    main()
