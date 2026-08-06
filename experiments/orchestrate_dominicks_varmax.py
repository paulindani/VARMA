"""Fair VARMAX vs VARX/BVARX comparison on Dominick's DEMAND (units) with price-per-unit exogenous.

d endogenous = log units (top-d cats by total dollars; set via PANEL env), d exogenous = log price/unit (promo embedded in price).
W0-FROZEN: every estimator is fit ONCE on the first (W0) training window and forecasts all rolling test
origins from that frozen model (NO rolling refit); h=1,2,3 condition on KNOWN future prices; CV on W0 h=1 PLL.

Estimators (each CV'd per-W0, then fit once on W0 at the chosen config and frozen for the test):
  * stay        -- stay-in-place baseline / random walk (level unchanged: diff=0 / last level)
  * tmean       -- training-set mean baseline (forecast = avg growth over the W0 training window)
  * comp_armax  -- componentwise (per-product) ARMAX via statsmodels SARIMAX (order (p,0,q), no seasonal):
                   each category's log-unit growth ~ its own log-price growth (contemporaneous exog, known
                   future price); (p,q) chosen by W0 h=1 CV SEPARATELY per product
  * varx / bvarx-- VAR(p)+X ridge / Bayesian; CV order (1,1)..(10,10) [AR p, exo terms p] x (vd,vo,vx)
  * varmax_rls / varmax_jmap -- VARMA(p,q)+X (s exo lags); CV (p,q,s) (1,1,1)..(4,4,4) x beta
Transform via env (diff|levels).  Per-estimator checkpoints -> resumable.
"""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '16')   # OpenBLAS builds cap at 64/128 threads; uncapped -> segfault on many-core hosts
import time, numpy as np, pandas as pd, multiprocessing as mp
TRANSFORM = 'diff'   # first-differences (growth) only; levels support archived
WIN = int(os.environ.get('WIN', '299')); H_MAX = int(os.environ.get('H_MAX', '3'))
M = int(os.environ.get('M', '30')); VAL_FRAC = float(os.environ.get('VAL_FRAC', '0.20'))
SIGMA_SEL = 'grid-PLL'                 # VARMA(X) sigma: dyadic grid (grid_cv.py), out-of-sample h=1
#                                        PLL.  NM-60 retired -> Archive/nm_cv_retired_20260728/
VARX_SIGMA_DIAG = float(os.environ.get('VARX_SIGMA_DIAG', '2.0'))  # VARX/BVARX baselines use the SAME
#                                        dyadic sigma_off grid as RLS/JMAP; their diagonal prior
#                                        variance is pinned at VARX_SIGMA_DIAG**2 (matches sigma_diag).
VARMA_PQS = [tuple(int(v) for v in o.split('-')) for o in os.environ.get('VARMA_PQS', '1-1-1,2-2-2,3-3-3,4-4-4').split(',')]
VARX_ORDERS = [int(x) for x in os.environ.get('VARX_ORDERS', '1,2,3,4,5,6,7,8,9,10').split(',')]
ARMAX_PMAX = int(os.environ.get('ARMAX_PMAX', '3')); ARMAX_QMAX = int(os.environ.get('ARMAX_QMAX', '3'))   # comp ARMAX(p,q,r) CV grid
ARMAX_RMAX = int(os.environ.get('ARMAX_RMAX', '3'))   # comp ARMAX exogenous (own-price) lag order r (0..RMAX)
SM_MAXITER = int(os.environ.get('SM_MAXITER', '50'))                                                       # statsmodels SARIMAX L-BFGS cap
MAXITER = int(os.environ.get('MAXITER', '2000')); MAXCOR = int(os.environ.get('MAXCOR', '100'))
REFIT_MAXITER = int(os.environ.get('REFIT_MAXITER', '2000'))   # W0 fit (same 2000 budget, no heavy refit)
POOL = int(os.environ.get('POOL', '5'))
ESTIMATORS = [e for e in os.environ.get('ESTIMATORS', 'tmean,stay,comp_armax,varx,bvarx,varmax_rls,varmax_jmap').split(',') if e]
OUT = os.environ.get('OUT', 'dominicks_varmax_units.npz')
PANEL = os.environ.get('PANEL', 'Data/dominicks/dominicks_varmax_top5.npz')   # top-N panel; d inferred from its columns
NU0_ENV = os.environ.get('NU0', '')          # '' -> default d+4 (IW(I_d,d+4)); NU0=0 + PSI0=zero -> Jeffreys IW(0,0)
PSI0_KIND = os.environ.get('PSI0', 'eye')    # 'eye' -> Psi_0 = I_d ; 'zero' -> Psi_0 = 0
PSI0_SCALE = float(os.environ.get('PSI0_SCALE', '1.0'))   # scalar x scale matrix; e.g. PSI0_SCALE=8 NU0=14 -> IW((d+1)I,2d) at d=7


def _prior(d):                               # (Psi_0, nu_0) for the IW(Sigma) prior; env-configurable, used at ALL sites
    Psi0 = np.zeros((d, d)) if PSI0_KIND == 'zero' else PSI0_SCALE * np.eye(d)
    return Psi0, (float(NU0_ENV) if NU0_ENV != '' else float(d + 4))


def _prep():
    z = np.load(PANEL, allow_pickle=True)
    U, D = z['units'].astype(float), z['dollars'].astype(float)
    nanU = np.isnan(U)
    fill = lambda A: pd.DataFrame(A).ffill().bfill().values
    Uf, Df = fill(U), fill(D); price = Df / np.maximum(Uf, 1e-9)
    lu, lp = np.log(np.maximum(Uf, 1.0)), np.log(np.maximum(price, 1e-9))
    endo, exo = np.diff(lu, axis=0), np.diff(lp, axis=0)   # first-differences (growth); levels archived
    valid = (~nanU[:-1]) & (~nanU[1:])
    T, d = endo.shape; foh = WIN; NW = T - H_MAX - foh
    mu, sg = endo[:WIN].mean(0), endo[:WIN].std(0) + 1e-8; Z = (endo - mu) / sg
    emu, esg = exo[:WIN].mean(0), exo[:WIN].std(0) + 1e-8; Xe = (exo - emu) / esg   # price, contemporaneous (unshifted)
    Xs = np.vstack([Xe[1:], Xe[-1:]])                                              # shifted for VARMAX lagged convention
    return Z, Xe, Xs, valid.astype(bool), d, foh, NW, T, mu, sg


class _ExoMaskPLL:
    """Out-of-sample h=1 predictive NLL with the price exogenous and the missing-data mask.

    A module-level CLASS, not a closure, so it can be pickled to grid_cv's spawn workers and the
    sigma grid runs one process per point (a closure over Z/Xs/VALID cannot cross that boundary and
    silently forced the sequential path).  Instances hold only arrays and ints.
    """
    def __init__(self, is_varmax, M, d, Z, Xs, cv_origins, VALID):
        self.is_varmax, self.M, self.d = bool(is_varmax), int(M), int(d)
        self.Z, self.Xs = np.asarray(Z), np.asarray(Xs)
        self.cv_origins, self.VALID = list(cv_origins), np.asarray(VALID)

    def __call__(self, A_yy, A_yx, Sigma):
        from varma import pll_cv as PLL
        Pyy = np.asarray(A_yy)[0]
        Pyx = (np.asarray(A_yx)[0] if (self.is_varmax and A_yx is not None)
               else np.zeros((self.M, self.d, 0)))
        return PLL.pll_h1(lambda o: _hstep_varmax(Pyy, Pyx, self.Z, self.Xs, o, 1)[0],
                          Sigma, self.cv_origins, self.VALID, self.Z)


def _hstep_varmax(Pi_yy, Pi_yx, Z, Xs, o, H):
    m, d, dx = Pi_yx.shape; ybuf = [np.asarray(Z[o - l]) for l in range(m)]; out = []
    for h in range(1, H + 1):
        yh = np.einsum('lab,lb->a', Pi_yy, np.stack(ybuf))
        if dx > 0:
            xseg = Xs[o + h - 1 - np.arange(m)]
            yh = yh + np.einsum('lab,lb->a', Pi_yx, xseg)
        out.append(yh); ybuf = [yh] + ybuf[:-1]
    return np.array(out)                                                            # (H,d)


def _hstep_varx(Phi, Bx, Z, Xe, o, H):
    p, d, _ = Phi.shape; sx = Bx.shape[0]; dx = Bx.shape[2]; ybuf = [np.asarray(Z[o - l]) for l in range(p)]; out = []
    for h in range(1, H + 1):
        yh = np.einsum('lab,lb->a', Phi, np.stack(ybuf))
        if dx > 0:
            yh = yh + np.einsum('lab,lb->a', Bx, Xe[o + h - np.arange(sx)])
        out.append(yh); ybuf = [yh] + ybuf[:-1]
    return np.array(out)


def _lagx(xfull, r):
    """(T, r+1): col j = x_{t-j} (own price at lags 0..r)."""
    Tn = xfull.shape[0]; cols = []
    for j in range(r + 1):
        c = np.empty(Tn); c[j:] = xfull[:Tn - j]; c[:j] = xfull[0]; cols.append(c)
    return np.stack(cols, 1)


def _armax_cv_worker(job):
    """comp_armax: CV one product's (p,q,r) grid in its own process (products are independent)."""
    import warnings; warnings.filterwarnings('ignore')
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    yi, xfull, cvf, foh = job['y'], job['x'], job['cvf'], job['foh']
    bi = None
    for (p, q, r) in job['PQR']:
        Xl = _lagx(xfull, r)
        try:
            res = SARIMAX(yi[:cvf], exog=Xl[:cvf], order=(p, 0, q), trend='n',
                          enforce_stationarity=True,
                          enforce_invertibility=True).fit(disp=0, maxiter=job['sm_maxiter'])
            pred = np.asarray(res.apply(yi[:foh], exog=Xl[:foh]).get_prediction().predicted_mean)
            rtr = pred[1:cvf] - yi[1:cvf]; rtr = rtr[np.isfinite(rtr)]
            sig2 = max(float(np.mean(rtr ** 2)), 1e-8); tot = 0.0; n = 0
            for o in job['cv_origins']:
                if job['vmask'][o + 1]:
                    e = pred[o + 1] - yi[o + 1]; tot += np.log(sig2) + e * e / sig2; n += 1
            vm = tot / max(n, 1)
        except Exception:
            vm = float('inf')
        if bi is None or vm < bi[0]:
            bi = (vm, p, q, r)
    return job['i'], bi


def _armax_fit_worker(job):
    """comp_armax: frozen-W0 fit of one product; ships back the parameter vector (the parent
    rebuilds the results object with .smooth(params), the same frozen model)."""
    import warnings; warnings.filterwarnings('ignore')
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    p, q, r = job['pqr']
    Xl = _lagx(job['x'], r)
    try:
        res = SARIMAX(job['y'][job['sw']:job['foh']], exog=Xl[job['sw']:job['foh']],
                      order=(p, 0, q), trend='n', enforce_stationarity=True,
                      enforce_invertibility=True).fit(disp=0, maxiter=job['sm_maxiter'])
        return job['i'], np.asarray(res.params)
    except Exception:
        return job['i'], None


def _varxfit(Ymat, Xmat, p_, vd, vo, vx, d, d_x, is_b):
    """One VARX/BVARX fit -> (Phi (p,d,d), Bx (sx,d,d_x)); module-level so CV workers share it."""
    from varma.baselines import varx as VX
    xl = p_ - 1
    if is_b:
        Bs = VX.bvarx_fit(Ymat, Xmat, p_, xl, vd, vo, vx, n_samples=120, seed=0)
        Bm = Bs.mean(0)                                  # (d, p*d + sx*dx) posterior-mean coefficients
        Phi = Bm[:, :p_ * d].reshape(d, p_, d).transpose(1, 0, 2)
        sx = 1 + xl; Bx = Bm[:, p_ * d:].reshape(d, sx, d_x).transpose(1, 0, 2)
    else:
        Phi, Bx = VX.varx_fit(Ymat, Xmat, p_, xl, vd, vo, vx)
    return Phi, Bx


def _varx_cv_worker(job):
    """varx/bvarx: score one (order, sigma) candidate in its own process, by the same PLL."""
    from varma import pll_cv as PLL
    Z, Xe, cvf = job['Z'], job['Xe'], job['cvf']; d = Z.shape[1]
    Phi, Bx = _varxfit(Z[:cvf], Xe[:cvf], job['p'], job['vd'], job['vo'], job['vx'],
                       d, Xe.shape[1], job['is_b'])
    p_ = Phi.shape[0]
    R = [Z[o + 1] - _hstep_varx(Phi, Bx, Z, Xe, o, 1)[0] for o in range(p_ - 1, cvf - 1)]
    Sig = PLL.emp_sigma(np.asarray(R))
    val = PLL.pll_h1(lambda o: _hstep_varx(Phi, Bx, Z, Xe, o, 1)[0], Sig,
                     job['cv_origins'], job['VALID'], Z)
    return float(val), job['p'], job['vd'], job['vo'], job['vx']


def _cv_pool(n):
    import concurrent.futures as cf
    return cf.ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context('spawn'))


def run_cell(est):
    ckpt = OUT.replace('.npz', f'_{est}_ckpt.npz')
    if os.environ.get('RESUME') and os.path.exists(ckpt):
        d_ = dict(np.load(ckpt, allow_pickle=True)); ph = np.asarray(d_['perh'])
        return est, float(ph[0]), 0.0, 'resumed', ph
    import jax; jax.config.update('jax_enable_x64', True)
    import jax.numpy as jnp
    from varma import core as _V0; _V0.set_spr_cap(_V0.SPR_CAP_DEFAULT)    # fixed PAR cap (numerical safeguard),
    #   set before ANY trace (baked into the executables); covers rls/jmap via _sx_par
    Z, Xe, Xs, VALID, d, foh, NW, T, mu, sg = _prep()
    t0 = time.time(); sw = foh - WIN
    valn = int(round(VAL_FRAC * WIN)); cvf = foh - valn
    cv_origins = list(range(cvf, foh - H_MAX))     # W0 val origins (targets in-window)

    def roll_eval(fc_fn, n_folds=4):              # EQUAL-WEIGHT per-origin MSE over test origins (matches the DM metric)
        OL = np.full((NW, H_MAX), np.nan)         # per-origin mean-over-valid-channel SE (table + DM/MCS use the same array)
        bnd = np.linspace(0, NW, n_folds + 1).astype(int)   # contiguous fold boundaries over the NW origins
        for k in range(NW):
            o = foh + k; fc = fc_fn(o, H_MAX)      # (H_MAX,d)
            for h in range(H_MAX):
                vmk = VALID[o + 1 + h]; cn = float(vmk.sum())          # valid (non-missing) channels at this origin/horizon
                if cn > 0:
                    e = (fc[h] - Z[o + 1 + h])[vmk]; OL[k, h] = float((e ** 2).sum()) / cn
        perh = np.nanmean(OL, axis=0)             # average the per-origin (per-channel-mean) SE EQUALLY over origins
        slc = np.array([np.nanmean(OL[bnd[i]:bnd[i + 1]], axis=0) for i in range(n_folds)])
        return perh, slc, OL                       # (perh (H,), per-fold (n_folds,H), per-origin (NW,H))

    if est == 'stay':
        base = (np.zeros(d) - mu) / sg   # stay-in-place / RW = zero growth (diff=0) in z-space
        def fc(o, H):
            return np.array([base for _ in range(H)])
        ph, ph_sl, ol = roll_eval(fc)
        np.savez(ckpt, est=est, perh=ph, perh_slices=ph_sl, oloss=ol, n_windows=NW,
                 runtime=float(time.time() - t0))
        return est, float(ph[0]), time.time() - t0, 'stay-in-place (RW)', ph

    if est == 'tmean':                    # training-set mean = avg growth over the W0 training window (frozen)
        mz0 = Z[sw:foh].mean(0)           # z-space mean growth on W0; ~0 since growth is near-centred
        def fc(o, H):
            return np.array([mz0 for _ in range(H)])
        ph, ph_sl, ol = roll_eval(fc)
        np.savez(ckpt, est=est, perh=ph, perh_slices=ph_sl, oloss=ol, n_windows=NW,
                 runtime=float(time.time() - t0))
        return est, float(ph[0]), time.time() - t0, 'training-set mean', ph

    if est == 'comp_armax':               # componentwise (per-product) ARMAX(p,q,r) via statsmodels SARIMAX
        import warnings; warnings.filterwarnings('ignore')
        from statsmodels.tsa.statespace.sarimax import SARIMAX
        PQR = [(p, q, r) for p in range(ARMAX_PMAX + 1) for q in range(ARMAX_QMAX + 1) for r in range(ARMAX_RMAX + 1)]
        Zc = np.asarray(Z); Xc = np.asarray(Xe)                                       # endo = log-unit growth; exo = own log-price
        def _sx(y, X, p, q):
            return SARIMAX(y, exog=X, order=(p, 0, q), trend='n',
                           enforce_stationarity=True, enforce_invertibility=True)
        # --- per-product CV of (p,q,r), the PRODUCTS in parallel (they share nothing) --------------
        t_cv0 = time.time()
        jobs = [dict(i=i, y=Zc[:, i], x=Xc[:, i], cvf=cvf, foh=foh, PQR=PQR,
                     cv_origins=list(cv_origins), vmask=np.asarray(VALID[:, i]),
                     sm_maxiter=SM_MAXITER) for i in range(d)]
        best_pqr = [None] * d
        with _cv_pool(min(d, os.cpu_count() or 4)) as ex:
            for i, bi in ex.map(_armax_cv_worker, jobs):
                best_pqr[i] = (bi[1], bi[2], bi[3])
                print(f"  [comp_armax] cat {i}: (p,q,r)=({bi[1]},{bi[2]},{bi[3]}) val NLL={bi[0]:.4f}", flush=True)
        t_cv_s = time.time() - t_cv0
        Xlag = [_lagx(Xc[:, i], best_pqr[i][2]) for i in range(d)]                    # per-product lagged-price design (full series)
        # --- W0-frozen: the d one-off fits in parallel; parent rebuilds results via .smooth(params) ---
        t_rf0 = time.time()
        jobs = [dict(i=i, y=Zc[:, i], x=Xc[:, i], sw=sw, foh=foh, pqr=best_pqr[i],
                     sm_maxiter=SM_MAXITER) for i in range(d)]
        pars = [None] * d
        with _cv_pool(min(d, os.cpu_count() or 4)) as ex:
            for i, prm in ex.map(_armax_fit_worker, jobs):
                pars[i] = prm
        res0 = []
        for i in range(d):
            p, q, r = best_pqr[i]
            try:
                assert pars[i] is not None
                res0.append(_sx(Zc[sw:foh, i], Xlag[i][sw:foh], p, q).smooth(pars[i]))
            except Exception:
                res0.append(None)
        t_rf_s = time.time() - t_rf0
        def fc(o, H):
            out = np.zeros((H, d))
            for i in range(d):
                if res0[i] is None:
                    continue
                try:                                                                  # FROZEN params filtered to origin o; forecast with known future prices
                    ro = res0[i].apply(Zc[sw:o + 1, i], exog=Xlag[i][sw:o + 1])
                    out[:, i] = np.asarray(ro.get_forecast(steps=H, exog=Xlag[i][o + 1:o + 1 + H]).predicted_mean)
                except Exception:
                    out[:, i] = 0.0                                                   # fallback: zero growth (stay-in-place)
            return out
        ph, ph_sl, ol = roll_eval(fc)
        np.savez(ckpt, est=est, perh=ph, perh_slices=ph_sl, oloss=ol, pqr=np.array(best_pqr), n_windows=NW,
                 t_cv=t_cv_s, t_refit=t_rf_s, runtime=float(time.time() - t0))
        return est, float(ph[0]), time.time() - t0, f"comp ARMAX pqr={best_pqr}", ph

    if est in ('varx', 'bvarx'):
        from varma import grid_cv as GC
        is_b = (est == 'bvarx')
        # SAME selector as RLS/JMAP: one dyadic sigma_off ladder x the order grid, scored by the
        # same out-of-sample h=1 PLL; the DIAGONAL prior variance is pinned at VARX_SIGMA_DIAG**2.
        # The (order, sigma) candidates share nothing, so they run ONE PROCESS EACH, in parallel.
        # varx/bvarx take VARIANCES, hence the squares.
        t_cv0 = time.time()
        vd_pin = VARX_SIGMA_DIAG ** 2
        jobs = [dict(Z=np.asarray(Z), Xe=np.asarray(Xe), cvf=cvf, p=p_, vd=float(vd_pin),
                     vo=float(so) ** 2, vx=float(so) ** 2, is_b=is_b,
                     cv_origins=list(cv_origins), VALID=np.asarray(VALID))
                for p_ in VARX_ORDERS for so in GC.GRID]
        best = None
        with _cv_pool(min(len(jobs), os.cpu_count() or 4)) as ex:
            for vm, p_, vd, vo, vx in ex.map(_varx_cv_worker, jobs):
                if best is None or vm < best[0]:
                    best = (vm, p_, vd, vo, vx)
        t_cv_s = time.time() - t_cv0
        _, bp, bvd, bvo, bvx = best
        print(f"  [{est}] CV(PLL) -> p={bp} vd={bvd:g} vo={bvo:g} vx={bvx:g} (val {best[0]:.4f})", flush=True)
        # --- W0-frozen: fit ONCE on the W0 window, forecast every origin from the frozen fit ---
        t_rf0 = time.time()
        if is_b:
            # GENUINE posterior model averaging: iterate the h-step forecast per posterior draw and
            # average the forecasts (at h=1 this coincides with the posterior-mean plug-in).
            from varma.baselines import varx as VX
            Bs = VX.bvarx_fit(Z[sw:foh], Xe[sw:foh], bp, bp - 1, bvd, bvo, bvx, n_samples=120, seed=0)
            dx = Xe.shape[1]
            draws = [(Bm[:, :bp * d].reshape(d, bp, d).transpose(1, 0, 2),
                      Bm[:, bp * d:].reshape(d, bp, dx).transpose(1, 0, 2)) for Bm in Bs]
            def fc(o, H):
                F = np.zeros((H, d))
                for Phi_, Bx_ in draws:
                    F += _hstep_varx(Phi_, Bx_, Z, Xe, o, H)
                return F / len(draws)
        else:
            Phi0, Bx0 = _varxfit(Z[sw:foh], Xe[sw:foh], bp, bvd, bvo, bvx, d, Xe.shape[1], is_b)
            def fc(o, H):
                return _hstep_varx(Phi0, Bx0, Z, Xe, o, H)
        t_rf_s = time.time() - t_rf0
        ph, ph_sl, ol = roll_eval(fc)
        np.savez(ckpt, est=est, perh=ph, perh_slices=ph_sl, oloss=ol, p=bp, vd=bvd, vo=bvo, vx=bvx, n_windows=NW,
                 t_cv=t_cv_s, t_refit=t_rf_s, runtime=float(time.time() - t0))
        return est, float(ph[0]), time.time() - t0, f"{est.upper()}(p={bp},vd={bvd:g},vo={bvo:g},vx={bvx:g})", ph

    if est == 'bigtime':                       # sparse VARX via bigtime (R subprocess); m-agnostic, price exo
        import dominicks_bigtime_varx as BT
        ph, ph_sl, ol, bp, bli = BT.run_bigtime()
        np.savez(ckpt, est=est, perh=ph, perh_slices=ph_sl, oloss=ol, p=bp, li=bli, n_windows=NW,
                 runtime=float(time.time() - t0))
        return est, float(ph[0]), time.time() - t0, f"sparse VARX bigtime(p={bp},li={bli})", ph

    # --- VARMA (units only) / VARMAX (price exo): rls/jmap via grid-CV ---
    #     (general API in varmax.py; non-seasonal so P=Q=0, exo lags sx=s, d_x=d for varmax_*)
    from varma import core as V; from varma import hr_pilot as HP; from varma import grid_cv as GC
    is_varmax = est.startswith('varmax_')      # varmax_* condition on price exo; varma_* are units-only (X=None)
    method = 'jmap' if est.endswith('jmap') else 'rls'
    Xfit = Xs if is_varmax else None           # exogenous = shifted price (VARMAX) or None (VARMA)
    dx = d if is_varmax else 0

    if method in ('rls', 'jmap'):              # dyadic sigma grid + out-of-sample PLL; CV the lag too
        _vpll = _ExoMaskPLL(is_varmax, M, d, Z, Xs, cv_origins, VALID)   # picklable -> parallel grid
        Psi0, nu0 = _prior(d)

        def _cv_orders(meth, v0=0.3, x0a=None, pqs=None):     # grid sigma-CV per candidate order, best by val PLL
            bst = None
            for (p_, q_, s_) in (pqs or VARMA_PQS):
                if x0a is None:                              # HR pilot on the CV-train window
                    x0a_ = HP.pilot_x0(Z[:cvf], p_, q_, 0, 0, 0, s_, (Xfit[:cvf] if is_varmax else None))
                else:
                    x0a_ = x0a
                _, _, info = GC.grid_select(Z, Xfit, p_, q_, 0, 0, 0, s_, M, cvf, cvf, [], method=meth,
                                            Psi_0=Psi0, nu_0=nu0, pin_lag1=True, phi1_var=4.0, th1_var=4.0,
                                            val_fn=_vpll, refit=False, maxiter=MAXITER, maxcor=MAXCOR,
                                            x0=x0a_)
                if bst is None or info['val_pll'] < bst['val_pll']:
                    bst = dict(val_pll=info['val_pll'], p=p_, q=q_, s=s_, sigma=info['sigma'], order=info['groups'])
            return bst

        def _fit_at(meth, bp_, bq_, bs_, sig_, lo, hi, win_len, x_init=None, iters=None):  # one fit on Z[lo:hi]
            groups_, Dn_, base_ = V._sx_groups(bp_, bq_, 0, 0, bs_, d, dx, pin_lag1=True, phi1_var=4.0, th1_var=4.0)
            vvec_ = jnp.asarray(V._sx_vvec({k: sig_[k] ** 2 for k in groups_}, groups_, Dn_, base_))
            Psi_ = jnp.asarray(Psi0, jnp.float64); nu_ = jnp.asarray(nu0)
            stats_ = V._sx_window_stats(Z[lo:hi], (Xfit[lo:hi] if is_varmax else None), M, win_len, d, dx)
            if x_init is None:                           # HR pilot on the fit window itself
                x_init = HP.pilot_x0(Z[lo:hi], bp_, bq_, 0, 0, 0, bs_, (Xfit[lo:hi] if is_varmax else None))
            x_anchor = jnp.zeros(Dn_) if x_init is None else jnp.asarray(np.asarray(x_init), jnp.float64)
            return V._sx_map_core(bp_, bq_, 0, 0, 0, bs_, M, d, dx, meth, (iters or MAXITER), MAXCOR,
                                  *stats_, Psi_, nu_, vvec_, x_anchor)

        t_cv0 = time.time()
        best = _cv_orders(method)              # LIGHT protocol: both methods zeros-start, independent
        t_cv_s = time.time() - t_cv0
        bp, bq, bs = best['p'], best['q'], best['s']; sig = best['sigma']
        print(f"  [{est}] {SIGMA_SEL} -> (p,q,s)=({bp},{bq},{bs}) "
              f"sig={ {k: round(sig[k], 3) for k in best['order']} } (val NLL {best['val_pll']:.4f})", flush=True)
        t_rf0 = time.time()
        x0f, _, g0, Pyy0, Pyx0 = _fit_at(method, bp, bq, bs, sig, sw, foh, WIN, iters=REFIT_MAXITER)
        t_rf_s = time.time() - t_rf0
        Pyy0 = np.asarray(Pyy0); Pyx0 = (np.asarray(Pyx0) if is_varmax else np.zeros((M, d, 0)))
        print(f"  [{est}] W0-frozen fit |g|={float(g0):.1e}", flush=True)
        def fc(o, H):                          # W0-frozen: forecast every origin from the single W0 fit (NO rolling refit)
            return _hstep_varmax(Pyy0, Pyx0, Z, Xs, o, H)
        ph, ph_sl, ol = roll_eval(fc)
        np.savez(ckpt, est=est, perh=ph, perh_slices=ph_sl, oloss=ol, p=bp, q=bq, s=bs,
                 sig_phi_o=sig['phi_off'], sig_th_o=sig['theta_off'],             # off-diag stdevs (ckpt record)
                 sig_B_direct=float(sig.get('B_direct', 0.0)), sig_B_indirect=float(sig.get('B_indirect', 0.0)),
                 is_varmax=is_varmax, sigma=np.array([sig[k] for k in best['order']]),
                 sigma_keys=np.array(best['order'], dtype=object), n_windows=NW,
                 t_cv=t_cv_s, t_refit=t_rf_s, runtime=float(time.time() - t0),
                 x_opt=np.asarray(x0f))        # fitted PAR params of the W0-frozen fit
        return est, float(ph[0]), time.time() - t0, f"{'VARMAX' if is_varmax else 'VARMA'}({bp},{bq},{bs})[{method},{SIGMA_SEL}]", ph



def main():
    Z, Xe, Xs, VALID, d, foh, NW, T, mu, sg = _prep()
    print(f"=== Dominick's units~price | {TRANSFORM} | endo {d} exo {d} | WIN={WIN} | {NW} rolling origins "
          f"| H={H_MAX} | CV h1 | {' '.join(ESTIMATORS)} ===", flush=True)
    res = {}
    # Estimators run strictly ONE AT A TIME (clean per-estimator runtimes: nothing else compute-
    # heavy shares the machine).  The parallelism lives INSIDE each estimator: grid_cv's per-sigma
    # process grid for the PAR-shrinkage models, and _cv_pool over the CV candidates (products for
    # comp_armax, (order, sigma) pairs for varx/bvarx).
    for e in ESTIMATORS:
        est, m1, wall, extra, ph = run_cell(e)
        res[est] = ph; print(f"  {est:13}: h1={m1:.4f} ({wall:.0f}s) {extra}", flush=True)
    print(f"\n=== LEADERBOARD (units~price, {TRANSFORM}, per-h MSE) ===", flush=True)
    for est in sorted(res, key=lambda e: res[e][0]):
        ph = res[est]; print(f"  {est:13} h1={ph[0]:.4f}  h2={ph[1]:.4f}  h3={ph[2]:.4f}  mean={ph.mean():.4f}", flush=True)
    merged = dict(np.load(OUT, allow_pickle=True)) if os.path.exists(OUT) else {}   # MERGE: don't clobber estimators from a previous partial run
    merged.update({e: res[e] for e in res})
    np.savez(OUT, **merged)
    print(f"  saved {OUT}  ({', '.join(sorted(merged))})", flush=True)
    try:                                       # Diebold-Mariano table over all methods present (per-origin oloss)
        from varma import dm_report; dm_report.report_dominicks(OUT, label='tab:dominicks_dm')
    except Exception as e:
        print(f"  [dm_report skipped: {e}]", flush=True)


if __name__ == '__main__':
    main()
