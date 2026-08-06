"""General-API seasonal rolling driver for the Singapore / Beijing paper experiments (ridge prior, NO
Student-t).  Faithful port of the archived canonical orchestrators (beijing_o3_orchestrator.py,
sg_benchmark.py) onto the single general seasonal-VARMAX API in varmax.py.

Same data prep + yearly-window protocol + model suite as the paper, but every seasonal/dense/seasonal-VAR
fit uses the RIDGE prior (seasonal_varmax_map, sigma={group:std}) instead of the
old marginalized-Student-t fit_sarma.  Continuous ridge variances are chosen by a small GRID over the
off-diagonal ridge variance + order (the ridge analog of the canonical beta_off grid) -- tractable at
m=1024 over yearly windows, where a continuous per-window search would be prohibitive.

Model suite (per paper tab:singapore / tab:beijing):
  seasonal VARMA(p,p,p,p)_s  rls/jmap   |  dense VARMA(p,p) rls/jmap   |  seasonal VAR(p,0,p,0)_s rls/jmap
  ridge VAR(p) | Bayesian VAR(p) | comp AR(p) | comp ARMA(p,p) | bigtime sparse VAR/VARMA | tmean | stay(RW)

One stage:
  STAGE=cvtest : CV (grid) + test/refit for every model; saves per-model ckpts + best-jmap config.

Eval: forecast yhat_t = sum_l A[h-1,l] Z[t-h-l]; per-(component,horizon) masked MSE; components aggregated
by GEOMETRIC mean; windows by arithmetic mean (paper: "averaged over the test years").  Per-origin loss
(arithmetic mean over observed components) saved as oloss (n,H) for Diebold-Mariano (dm_report)."""
import os, sys, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jax
jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
from varma import core as V
from varma.baselines import var as VB
from varma import hr_pilot as HP
import beijing_deseason as BD                                   # calendar_design_interp, month/dow tent bases, FLOOR

H_MAX = int(os.environ.get('H_MAX', '6'))
PHI1V = float(os.environ.get('PHI1V', '4.0'))                  # fixed lag-1 own-diagonal ridge variance

# --------------------------------------------------------------------------- #
RESUME = os.environ.get('RESUME', '') not in ('', '0')         # skip models that already have a ckpt


# --------------------------------------------------------------------------- #
#  deseasonalization (causal): log(opt) -> calendar design (+trend) -> per-col OLS on train -> /train SD
# --------------------------------------------------------------------------- #
def deseason(M, hours, obs, fit_n, trend, logclip=None):
    """M (T,d) raw; fit OLS+SD on rows (<fit_n)&obs only (causal); return Z (T,d) standardized anomalies."""
    T, d = M.shape
    Y = np.log(np.clip(M, logclip, None)) if logclip is not None else M.astype(float)
    Xc, _ = BD.calendar_design_interp(hours)
    X = np.column_stack([Xc, (np.arange(T) / T).reshape(-1, 1)]) if trend else Xc
    fm = np.arange(T) < fit_n
    Z = np.empty((T, d))
    for k in range(d):
        rows = fm & obs[:, k]
        b, *_ = np.linalg.lstsq(X[rows], Y[rows, k], rcond=None)
        r = Y[:, k] - X @ b
        Z[:, k] = r / r[fm].std()
    return Z


# --------------------------------------------------------------------------- #
#  sigma dict for the ridge groups of a given (p,q,P,Q) seasonal-VARMA structure
# --------------------------------------------------------------------------- #
def sigma_dict(p, q, P, Q, d, s_off, s_diag):
    """{group: std} for every _sx_groups group: off-groups -> s_off, diag-groups -> s_diag (lag-1 regular
    own-diagonals are pinned to PHI1V inside _sx_groups.base and are NOT in this dict)."""
    groups = V._sx_groups(p, q, P, Q, 0, d, 0, pin_lag1=True, phi1_var=PHI1V, th1_var=PHI1V)[0]
    return {g: (s_off if 'off' in g else s_diag) for g in groups}


# --------------------------------------------------------------------------- #
#  scoring:  sp (d, H) masked-mean MSE  +  oloss (n, H) per-origin mean-over-observed-comps SE
# --------------------------------------------------------------------------- #
def score(A, nlag, Z, mask, lo, hi, h_list):
    H = len(h_list)
    n = hi - lo
    sp = np.full((Z.shape[1], H), np.nan)
    ol = np.full((n, H), np.nan)
    for hi_, h in enumerate(h_list):
        t = np.arange(lo, hi)
        t = t[(t - h - (nlag - 1)) >= 0]
        if not len(t):
            continue
        idx = (t - h)[:, None] - np.arange(nlag)[None, :]
        pr = np.einsum('lab,nlb->na', A[h - 1], Z[idx])             # (len(t), d) h-step forecast
        e2 = (pr - Z[t]) ** 2
        m = mask[t]
        sp[:, hi_] = np.nanmean(np.where(m, e2, np.nan), axis=0)    # per-component MSE over origins
        ol[t - lo, hi_] = np.nanmean(np.where(m, e2, np.nan), axis=1)  # per-origin mean over observed comps
    return sp, ol


# --------------------------------------------------------------------------- #
#  model fits -> (A_eff (H, nlag, d, d), nlag)
# --------------------------------------------------------------------------- #
def fitA(model, hp, Ztr, cfg):
    d = Ztr.shape[1]; n = Ztr.shape[0]; s = cfg['s']; m = cfg['m']
    iw = dict(Psi_0=np.eye(d), nu_0=float(d + 4))          # IW(I_d, d+4): finite second moments of Sigma
    base = ('sarma' if model.startswith('sarma') else 'varma' if model.startswith('varma')
            else 'svar' if model.startswith('svar') else model)
    if base in ('sarma', 'varma', 'svar'):
        p = hp['p']; method = 'jmap' if model.endswith('jmap') else 'rls'
        pq = {'sarma': (p, p, p, p), 'varma': (p, p, 0, 0), 'svar': (p, 0, p, 0)}[base]
        q_, P_, Q_ = pq[1], pq[2], pq[3]
        sd = hp['sigma'] if 'sigma' in hp else sigma_dict(p, q_, P_, Q_, d, hp.get('so', 0.3), hp.get('sdg', 2.0))
        A, _, finfo = V.seasonal_varmax_map(Ztr, None, p, q_, P_, Q_, s, 0, m, n, H_MAX, sigma=sd,
                                            method=method, pin_lag1=True, phi1_var=PHI1V, th1_var=PHI1V,
                                            maxiter=cfg['maxiter'], maxcor=cfg['maxcor'],
                                            x0=HP.pilot_x0(Ztr, p, q_, P_, Q_, s, 0, None), **iw)
        return np.asarray(A), m, np.asarray(finfo['x'])       # fitted PAR params (saved with the ckpt)
    if model == 'var':
        return np.asarray(VB._var_window_aeff_ridge(jnp.asarray(Ztr), hp['p'], H_MAX, hp['vd'], hp['vo'])), hp['p'], None
    if model == 'bvar':
        from varma.baselines import bayes as BV
        p = hp['p']; S = int(cfg.get('pma_draws', 0) or 0)
        Bhat, L, _ = BV.fit_fixed_sigma(np.asarray(Ztr), p, hp['vd'], hp['vo'], n_iter=3)
        if S > 0:
            # GENUINE posterior model averaging: the h-step forecast is linear in the iterated
            # coefficient maps A_eff given the history, so averaging the per-draw A_eff is exactly
            # the posterior-predictive mean (at h=1 it coincides with the posterior-mean plug-in).
            Bs = BV.sample_coef(Bhat, L, S, np.random.default_rng(0))
            A = np.zeros((H_MAX, p, d, d))
            for Bm in Bs:
                Pi = np.stack([Bm[:, l * d:(l + 1) * d] for l in range(p)])
                Ai, _ = V._compute_A_from_Pi_varmax(jnp.asarray(Pi), jnp.zeros((p, d, 0)), H_MAX, p, d, 0)
                A += np.asarray(Ai)
            return A / S, p, None
        Pi = np.stack([Bhat[:, l * d:(l + 1) * d] for l in range(p)])
        A, _ = V._compute_A_from_Pi_varmax(jnp.asarray(Pi), jnp.zeros((p, d, 0)), H_MAX, p, d, 0)
        return np.asarray(A), p, None
    if model == 'comp_ar':
        return np.asarray(VB._indep_ar_window_aeff(jnp.asarray(Ztr), hp['p'], H_MAX, hp['rg'])), hp['p'], None
    if model == 'comp_arma':
        p = hp['p']; mc = cfg['mcomp']; AA = np.zeros((H_MAX, mc, d, d))
        sd = sigma_dict(p, p, 0, 0, 1, hp['so'], hp['sdg'])
        for k in range(d):
            Ak, _, _ = V.seasonal_varmax_map(Ztr[:, k:k + 1], None, p, p, 0, 0, s, 0, mc, n, H_MAX, sigma=sd,
                                             method='rls', pin_lag1=True, phi1_var=PHI1V, th1_var=PHI1V,
                                             maxiter=cfg['maxiter_c'], maxcor=50, Psi_0=np.eye(1), nu_0=5.0)
            AA[:, :, k, k] = np.asarray(Ak)[:, :, 0, 0]
        return AA, mc, None
    if model in ('tmean', 'stay'):
        A = np.zeros((H_MAX, 1, d, d))
        if model == 'stay':
            A[:, 0] = np.eye(d)
        return A, 1, None
    raise ValueError(model)


def _refit_window_worker(job):
    """One window refit in its own spawn process.  The windows of a model are independent once the
    CV configuration is frozen, so run() fans them out (WINDOW_WORKERS); caps are per-process
    globals and are re-set here, as in grid_cv's workers."""
    from varma import core as _V
    _V.set_spr_cap(job['spr_cap']); _V.set_kb_radius(job['kb_radius'])
    A, nlag, xw = fitA(job['model'], job['hp'], job['Ztr'], job['cfg'])
    return job['wi'], np.asarray(A), nlag, (None if xw is None else np.asarray(xw))


def _cv_baseline_worker(job):
    """Score one baseline CV candidate (fit on the CV-train slice + out-of-sample h=1 PLL) in its
    own process; the candidates of a grid share nothing, so they run one process each."""
    from varma import pll_cv as PLL
    from varma import core as _V
    _V.set_spr_cap(job['spr_cap']); _V.set_kb_radius(job['kb_radius'])
    A, nlag, _ = fitA(job['model'], job['hp'], job['Ztr'], job['cfg'])
    val = float(PLL.pll_aeff_h1(np.asarray(A), job['Z'], nlag, 0, job['sp_lo'], job['vorg'], job['VAL']))
    return job['k'], val


def _bigtime_window_worker(job):
    """One window's bigtime R fit in its own spawn process.  BT_DIR must be per-window: the R
    scratch files (z.csv, var*_cv.csv, ...) would otherwise be overwritten by concurrent windows.
    Setting the env BEFORE the first import of bigtime_units_pll pins it."""
    os.environ['BT_DIR'] = job['bt_dir']
    import bigtime_units_pll as BTU
    bt_A, _ = BTU.fit_bigtime_units(job['Ztr'], job['valn'], job['H'], job['d'], verbose=False)
    return job['wi'], {k: (None if bt_A.get(k) is None else np.asarray(bt_A[k]))
                       for k in ('bigtime_var', 'bigtime_varma')}


def hps(model, cfg):                                          # GRID hyperparameters for the baselines only
    G = cfg['grids']                                          # (the seasonal VARMA family uses grid-CV, see cv_pick)
    if model == 'var':   return [dict(p=p, vd=vd, vo=vo) for p in G['var_p'] for vd in G['var_vd'] for vo in G['var_vo']]
    if model == 'bvar':  return [dict(p=p, vd=vd, vo=vo) for p in G['bvar_p'] for vd in G['var_vd'] for vo in G['var_vo']]
    if model == 'comp_ar':   return [dict(p=p, rg=rg) for p in G['car_p'] for rg in G['car_rg']]
    if model == 'comp_arma': return [dict(p=p, so=G['so'][0], sdg=G['sdg']) for p in G['carma_p']]
    return [dict()]


def _base(model):
    return ('sarma' if model.startswith('sarma') else 'varma' if model.startswith('varma')
            else 'svar' if model.startswith('svar') else model)


# --------------------------------------------------------------------------- #
#  rolling driver
# --------------------------------------------------------------------------- #
def _geo(sp):                                                  # geomean over components -> (H,)
    return np.exp(np.nanmean(np.log(sp), axis=0))


def run(cfg, stage):
    M, hours, obs = cfg['load']()
    wins = cfg['windows'](hours)                               # list of (tr_lo, split, end) integer indices
    V.set_spr_cap(V.SPR_CAP_DEFAULT)                           # fixed PAR cap (numerical safeguard); set ONCE
    print(f'  [spr cap] c={V.SPR_CAP_DEFAULT:.5f}, K_B radius B={V._KB_RADIUS} (rls/jmap)', flush=True)
    h_list = list(range(1, H_MAX + 1)); lc = cfg.get('logclip')
    OUT = cfg['out']; label = cfg['label']; t0 = time.time()
    print(f"=== {label} [{stage}] {len(wins)} windows  m={cfg['m']} d={M.shape[1]}  s={cfg['s']} ===", flush=True)

    # precompute per-window Z (full + cv) once
    Zf, Zc, splits = [], [], []
    for (tr_lo, split, end) in wins:
        valn = cfg['val_days'] * 24
        Zf.append(deseason(M[tr_lo:end], hours[tr_lo:end], obs[tr_lo:end], split - tr_lo, cfg['trend'], lc))
        Zc.append(deseason(M[tr_lo:end], hours[tr_lo:end], obs[tr_lo:end], split - tr_lo - valn, cfg['trend'], lc))
        splits.append(split - tr_lo)

    def cv_pick(model, wi):
        Z = Zc[wi]; sp_lo = splits[wi] - cfg['val_days'] * 24; ob = obs[wins[wi][0]:wins[wi][2]]; d = Z.shape[1]
        base = _base(model)
        if base in ('sarma', 'varma', 'svar'):                # grid-CV over the ridge sigma; order by outer grid
            method = 'jmap' if model.endswith('jmap') else 'rls'
            vorg = list(range(sp_lo, splits[wi] - H_MAX, 24))
            best = None
            for p in cfg['grids'][base + '_p']:
                pq = {'sarma': (p, p, p, p), 'varma': (p, p, 0, 0), 'svar': (p, 0, p, 0)}[base]
                q_, P_, Q_ = pq[1], pq[2], pq[3]
                _x0 = HP.pilot_x0(Z[:sp_lo], p, q_, P_, Q_, cfg['s'], 0, None)
                from varma import grid_cv as GC                       # dyadic sigma_off grid, 8 INDEPENDENT fits
                _, _, info = GC.grid_select(Z[:splits[wi]], None, p, q_, P_, Q_, cfg['s'], 0, cfg['m'],
                                            splits[wi], sp_lo, vorg, method=method, Psi_0=np.eye(d),
                                            nu_0=float(d + 4), pin_lag1=True, phi1_var=PHI1V, th1_var=PHI1V,
                                            h_max=H_MAX, maxiter=cfg['cv_maxiter'], maxcor=cfg['maxcor'],
                                            refit=False, x0=_x0)
                val = float(info['val_pll'])
                print(f"    [cv {model} p={p}] valNLL={val:.4f}", flush=True)
                if best is None or val < best[0]:
                    best = (val, dict(p=p, sigma={k: float(v) for k, v in info['sigma'].items()}))
            return best[1]
        best = None                                           # GRID CV for the baselines, scored by the
        from varma import pll_cv as PLL                                # SAME out-of-sample h=1 predictive LL
        VAL = np.ones_like(Z, dtype=bool) if ob is None else np.asarray(obs[wins[wi][0]:wins[wi][2]], bool)
        vorg_b = list(range(sp_lo, splits[wi] - H_MAX, 24))
        cands = hps(model, cfg)
        CW = int(os.environ.get('CV_WORKERS', '0')) or min(len(cands), max(1, (os.cpu_count() or 4) - 2))
        if len(cands) > 1 and CW > 1:                        # candidates in parallel, one process each
            import concurrent.futures as _cf, multiprocessing as _mp
            _ck = {k: cfg[k] for k in ('s', 'm', 'maxiter', 'maxcor', 'mcomp', 'maxiter_c') if k in cfg}
            _ck['maxiter_c'] = cfg.get('maxiter_c', cfg['maxiter'])
            jobs = [dict(k=k, model=model, hp=hp, Ztr=np.asarray(Z[:sp_lo]), Z=np.asarray(Z),
                         sp_lo=sp_lo, vorg=vorg_b, VAL=np.asarray(VAL), cfg=_ck,
                         spr_cap=V._SPR_CAP, kb_radius=V._KB_RADIUS) for k, hp in enumerate(cands)]
            with _cf.ProcessPoolExecutor(max_workers=CW, mp_context=_mp.get_context('spawn')) as ex:
                for k, val in ex.map(_cv_baseline_worker, jobs):   # map preserves candidate order:
                    if best is None or val < best[0]:              # ties break to the earlier candidate,
                        best = (val, cands[k])                     # as in the sequential loop
        else:
            for hp in cands:
                A, nlag, _ = fitA(model, hp, Z[:sp_lo], cfg)
                val = float(PLL.pll_aeff_h1(np.asarray(A), Z, nlag, 0, sp_lo, vorg_b, VAL))
                if best is None or val < best[0]:
                    best = (val, hp)
        return best[1]

    if stage == 'cvtest':
        bestcfg = {}                                          # {wi: {model: hp}}  (saved with the run; stage)
        for model in cfg['models']:
            # ---- RESUME: skip a model that already has a checkpoint ------------------------------
            # seasonal_rolling used to refit everything on restart, so an interrupted cvtest stage
            # threw away hours of finished models.  The ckpt stores `hps` (str(dict) per window), and
            # every hp is a plain {p:int, sigma:{str:float}} / number dict, so bestcfg -- which the
            _cks = ([OUT.replace('.npz', f'_{n}_ckpt.npz') for n in ('bigtime_var', 'bigtime_varma')]
                    if model == 'bigtime' else [OUT.replace('.npz', f'_{model}_ckpt.npz')])
            if RESUME and all(os.path.exists(c) for c in _cks):
                if model == 'bigtime':                        # no hp/bestcfg to restore for the R baselines
                    print("  === [bigtime] RESUMED from ckpts (var + varma) ===", flush=True); continue
            _ck = _cks[0]
            if RESUME and os.path.exists(_ck):
                _d = dict(np.load(_ck, allow_pickle=True))
                _ok = True
                if 'hps' in _d:
                    import ast
                    for _wi, _h in enumerate(list(_d['hps'])):
                        try:
                            bestcfg.setdefault(_wi, {})[model] = ast.literal_eval(str(_h))
                        except Exception as _e:
                            _ok = False; print(f"  [{model}] ckpt hp unparsable ({_e}) -> refitting", flush=True)
                            break
                if _ok:
                    print(f"  === [{model}] RESUMED from ckpt "
                          f"perh={np.array2string(np.asarray(_d['perh']),precision=4)} ===", flush=True)
                    continue
            if model == 'bigtime':                            # sparse VAR/VARMA (R bigtime): per-window fit, both modes
                # The windows are independent (bigtime does its lag/penalty selection inside each
                # window), so they run one process each; every worker gets its OWN BT scratch dir.
                import concurrent.futures as _cf, multiprocessing as _mp, tempfile as _tf
                acc = {'bigtime_var': ([], []), 'bigtime_varma': ([], [])}; t1 = time.time()
                _btbase = os.environ.get('BT_DIR') or os.path.join(
                    os.environ.get('SCRATCH', _tf.gettempdir()), f'bt_units_{os.getpid()}')
                jobs = [dict(wi=wi, Ztr=np.asarray(Zf[wi][:splits[wi]]), valn=cfg['val_days'] * 24,
                             H=H_MAX, d=Zf[wi].shape[1], bt_dir=f'{_btbase}_w{wi}')
                        for wi in range(len(wins))]
                WW_bt = int(os.environ.get('WINDOW_WORKERS', '0')) or min(len(wins), 8)
                bt_res = {}
                with _cf.ProcessPoolExecutor(max_workers=WW_bt, mp_context=_mp.get_context('spawn')) as ex:
                    for wi, bt_A in ex.map(_bigtime_window_worker, jobs):
                        bt_res[wi] = bt_A
                for wi, (tr_lo, split, end) in enumerate(wins):
                    Z = Zf[wi]; ob = obs[tr_lo:end]
                    for name in acc:
                        if bt_res[wi].get(name) is not None:
                            A = np.asarray(bt_res[wi][name])
                            sp, ol = score(A, A.shape[1], Z, ob, splits[wi], end - tr_lo, h_list)
                            acc[name][0].append(sp); acc[name][1].append(ol)
                for name, (sps_, OL_) in acc.items():
                    if not sps_:
                        continue
                    olb = np.vstack(OL_); perh = np.nanmean(olb, axis=0)   # equal-weight per-origin mean (matches DM)
                    np.savez(OUT.replace('.npz', f'_{name}_ckpt.npz'), est=name, perh=perh, mse=float(perh.mean()),
                             oloss=olb, n_windows=len(wins), runtime=float(time.time() - t1))
                    print(f"  === [{name}] perh={np.array2string(perh,precision=4)} ({time.time()-t1:.0f}s) ===", flush=True)
                continue
            sps = []; OL = []; xws = []; t1 = time.time()
            hps_w = []
            for wi in range(len(wins)):                       # CV first (W0 only unless cv_per_window)
                hp = cv_pick(model, wi) if (cfg['cv_per_window'] or wi == 0) else bestcfg[0][model]
                bestcfg.setdefault(wi, {})[model] = hp; hps_w.append(hp)
            t_cv_s = time.time() - t1
            # Refit the windows CONCURRENTLY: with the configuration frozen the fits share nothing,
            # and the serial window loop was the main idle-core source in the campaign.  spawn
            # processes (JAX is not fork-safe); WINDOW_WORKERS=1 restores the sequential path.
            nw = len(wins)
            WW = int(os.environ.get('WINDOW_WORKERS', '0')) or min(nw, 8)
            t_rf0 = time.time()
            fits = {}
            if WW > 1 and not cfg['cv_per_window']:
                import concurrent.futures as _cf, multiprocessing as _mp
                _ck = {k: cfg[k] for k in ('s', 'm', 'maxiter', 'maxcor', 'mcomp', 'maxiter_c') if k in cfg}
                _ck['pma_draws'] = int(os.environ.get('BVAR_DRAWS', '120'))   # refits only; CV keeps the
                jobs = [dict(wi=wi, model=model, hp=hps_w[wi], Ztr=np.asarray(Zf[wi][:splits[wi]]),   # h=1-equivalent mean plug-in
                             cfg=_ck, spr_cap=V._SPR_CAP, kb_radius=V._KB_RADIUS) for wi in range(nw)]
                with _cf.ProcessPoolExecutor(max_workers=WW, mp_context=_mp.get_context('spawn')) as ex:
                    for wi, A, nlag, xw in ex.map(_refit_window_worker, jobs):
                        fits[wi] = (A, nlag, xw)
            else:
                _cseq = dict(cfg); _cseq['pma_draws'] = int(os.environ.get('BVAR_DRAWS', '120'))
                for wi in range(nw):
                    fits[wi] = fitA(model, hps_w[wi], Zf[wi][:splits[wi]], _cseq)
            t_rf_s = time.time() - t_rf0
            for wi, (tr_lo, split, end) in enumerate(wins):
                A, nlag, xw = fits[wi]
                xws.append(xw)
                sp, ol = score(A, nlag, Zf[wi], obs[tr_lo:end], splits[wi], end - tr_lo, h_list)
                sps.append(sp); OL.append(ol)
                hp_show = {k: v for k, v in hps_w[wi].items() if k not in ('cv_all', 'x0')}
                print(f"  [{model}] W{wi} hp={hp_show} geoMSE(h1,h{H_MAX})=({_geo(sp)[0]:.4f},{_geo(sp)[-1]:.4f}) "
                      f"({time.time()-t1:.0f}s)", flush=True)
            oloss = np.vstack(OL)
            perh = np.nanmean(oloss, axis=0)                   # equal-weight per-origin mean over all origins (matches DM)
            extra = ({'xopt': np.stack(xws)} if (xws and all(x is not None for x in xws)) else {})  # per-window fitted params
            np.savez(OUT.replace('.npz', f'_{model}_ckpt.npz'), est=model, perh=perh, mse=float(perh.mean()),
                     oloss=oloss, n_windows=len(wins), runtime=float(time.time() - t1),
                     t_cv=t_cv_s, t_refit=t_rf_s,
                     hps=np.array([str(bestcfg[wi][model]) for wi in range(len(wins))], dtype=object), **extra)
            print(f"  === [{model}] perh={np.array2string(perh,precision=4)} ({time.time()-t1:.0f}s) ===", flush=True)
        # persist best-jmap config per window (reproducibility / warm restarts)
        np.savez(OUT.replace('.npz', '_bestcfg.npz'),
                 bestcfg=np.array([bestcfg.get(wi, {}) for wi in range(len(wins))], dtype=object))
        print(f"=== {label} [cvtest] done ({time.time()-t0:.0f}s) -> {OUT} ===", flush=True)
        return

