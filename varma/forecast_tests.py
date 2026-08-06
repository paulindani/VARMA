"""Predictive-accuracy significance tests for the rolling-forecast experiments.

Two field-standard procedures, operating on PER-ORIGIN loss series (one scalar
loss per forecast origin, at a fixed horizon h):

  * diebold_mariano(...)  -- Diebold & Mariano (1995) paired test of equal
        predictive accuracy.  Uses the loss-differential series d_t = L1_t - L2_t
        with a Newey-West (Bartlett) HAC long-run variance (truncation lag h-1,
        the MA(h-1) structure of optimal h-step errors), and the Harvey,
        Leybourne & Newbold (1997) small-sample correction with a t_{n-1}
        reference distribution.

  * model_confidence_set(...)  -- Hansen, Lunde & Nason (2011) Model Confidence
        Set.  Iteratively eliminates the worst model until the survivors are
        statistically indistinguishable at level alpha.  The equivalence test is
        the range/deviation statistic T_max with a MOVING-BLOCK bootstrap (block
        length >= h to preserve the forecast-error dependence); the SAME time
        resample is applied to every model in a replicate, so cross-model
        correlation is retained.

Loss series are squared forecast errors aggregated over the d response channels
(mean over the valid/observed channels) at each origin; build them with
aggregate_origin_loss(...).

References:
  Diebold & Mariano (1995), J. Bus. Econ. Stat. 13(3):253-263.
  Harvey, Leybourne & Newbold (1997), Int. J. Forecasting 13(2):281-291.
  Hansen, Lunde & Nason (2011), Econometrica 79(2):453-497.
"""
import numpy as np
from scipy import stats


# --------------------------------------------------------------------------- #
#  loss construction                                                          #
# --------------------------------------------------------------------------- #
def aggregate_origin_loss(err, valid=None):
    """Per-origin scalar loss = mean squared error over the valid channels.

    err   : (n_origins, d) forecast errors at a fixed horizon (yhat - y).
    valid : (n_origins, d) bool/0-1 mask of observed (non-imputed) cells, or None.
    Returns (n_origins,) loss; origins with no valid cell are NaN (dropped by the tests).
    """
    err = np.asarray(err, float)
    se = err ** 2
    if valid is None:
        return se.mean(axis=1)
    v = np.asarray(valid, bool)
    cnt = v.sum(axis=1)
    tot = np.where(v, se, 0.0).sum(axis=1)
    with np.errstate(invalid='ignore', divide='ignore'):
        out = np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)
    return out


# --------------------------------------------------------------------------- #
#  Diebold-Mariano (1995) + Harvey-Leybourne-Newbold (1997) correction         #
# --------------------------------------------------------------------------- #
def _nw_lrv(d, lag):
    """Newey-West (Bartlett) long-run variance of the mean of series d."""
    d = d - d.mean()
    n = d.size
    g0 = float(d @ d) / n
    lrv = g0
    for k in range(1, lag + 1):
        gk = float(d[k:] @ d[:-k]) / n
        lrv += 2.0 * (1.0 - k / (lag + 1.0)) * gk
    return lrv


def diebold_mariano(loss1, loss2, h=1, hac_lag=None, names=('1', '2')):
    """Two-sided DM test that methods 1 and 2 have equal expected loss.

    loss1, loss2 : (n,) per-origin loss series (paired; NaNs dropped pairwise).
    h            : forecast horizon (sets the default HAC lag h-1).
    hac_lag      : override the Bartlett truncation lag (default h-1).
    Returns dict(stat, stat_hln, pval, dbar, n, h, favored, lrv).
      stat_hln/pval use the HLN small-sample correction and a t_{n-1} reference.
      favored = the name with the LOWER mean loss (None if dbar==0).
    """
    l1 = np.asarray(loss1, float); l2 = np.asarray(loss2, float)
    m = np.isfinite(l1) & np.isfinite(l2)
    d = l1[m] - l2[m]
    n = d.size
    lag = (h - 1) if hac_lag is None else hac_lag
    lag = int(min(max(lag, 0), max(n - 2, 0)))
    dbar = float(d.mean())
    if n < 3:
        return dict(stat=np.nan, stat_hln=np.nan, pval=np.nan, dbar=dbar, n=n,
                    h=h, favored=None, lrv=np.nan)
    lrv = _nw_lrv(d, lag)
    if lrv <= 0:
        lrv = float(((d - d.mean()) ** 2).mean())          # fall back to iid var
    stat = dbar / np.sqrt(lrv / n) if lrv > 0 else np.nan
    # Harvey-Leybourne-Newbold (1997) small-sample correction + t_{n-1} reference
    corr = np.sqrt(max(n + 1 - 2 * h + h * (h - 1) / n, 0.0) / n)
    stat_hln = stat * corr
    pval = float(2.0 * stats.t.sf(abs(stat_hln), df=n - 1)) if np.isfinite(stat_hln) else np.nan
    favored = None if dbar == 0 else (names[0] if dbar < 0 else names[1])
    return dict(stat=float(stat), stat_hln=float(stat_hln), pval=pval, dbar=dbar,
                n=n, h=h, favored=favored, lrv=float(lrv))


def dm_best_vs_rest(losses, names, h=1, hac_lag=None):
    """DM of the lowest-mean-loss method against every other method.

    losses : dict name -> (n,) per-origin loss series (common origin grid; NaNs ok).
    Returns (best_name, [dict per competitor]) where each dict has the competitor
    name, the signed %-gap in mean loss vs best, the HLN DM stat and p-value.
    """
    means = {k: np.nanmean(v) for k, v in losses.items()}
    best = min(means, key=means.get)
    rows = []
    for k in names:
        if k == best:
            continue
        r = diebold_mariano(losses[best], losses[k], h=h, hac_lag=hac_lag,
                            names=(best, k))
        gap = 100.0 * (means[k] - means[best]) / means[best]
        rows.append(dict(name=k, pct_gap=float(gap), dm=r['stat_hln'],
                         pval=r['pval'], n=r['n']))
    return best, means, rows


# --------------------------------------------------------------------------- #
#  Model Confidence Set (Hansen-Lunde-Nason 2011), T_max + moving-block boot   #
# --------------------------------------------------------------------------- #
def _block_indices(n, block, rng):
    """Moving-block bootstrap time indices of length n (blocks of consecutive t)."""
    nb = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=nb)
    idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]
    return idx


def model_confidence_set(losses, names, alpha=0.10, h=1, block=None, B=2000,
                         seed=0):
    """Hansen-Lunde-Nason MCS via the deviation statistic T_max.

    losses : dict name -> (n,) per-origin loss series (a COMMON finite origin
             grid is used: origins where any method is NaN are dropped).
    alpha  : MCS confidence level (set retained = those with MCS p-value > alpha).
    block  : moving-block length (default max(h, ceil(n**(1/3)))).
    Returns dict(mcs=[names in set], pvals={name: MCS p-value}, elim_order=[...],
                 mean_loss={name: ...}, n=..., block=...).
      MCS p-value > alpha  <=>  the model is in the alpha-MCS.
    """
    names = list(names)
    L = np.vstack([np.asarray(losses[k], float) for k in names])     # (m, n)
    good = np.all(np.isfinite(L), axis=0)
    L = L[:, good]
    m, n = L.shape
    rng = np.random.default_rng(seed)
    if block is None:
        block = max(int(h), int(np.ceil(n ** (1.0 / 3.0))))
    block = int(min(max(block, 1), n))
    mean_loss = {k: float(L[i].mean()) for i, k in enumerate(names)}

    # pre-draw B block-bootstrap index sets (shared across elimination rounds)
    boot_idx = [_block_indices(n, block, rng) for _ in range(B)]
    Lbar_boot_full = np.stack([L[:, ix].mean(axis=1) for ix in boot_idx])  # (B, m)

    alive = list(range(m))
    pvals = {}; elim_order = []
    running = 0.0
    while len(alive) > 1:
        idx = np.array(alive)
        Lbar = L[idx].mean(axis=1)                       # (k,)
        dev = Lbar - Lbar.mean()                         # deviation from set mean
        Lbar_b = Lbar_boot_full[:, idx]                  # (B, k)
        dev_b = Lbar_b - Lbar_b.mean(axis=1, keepdims=True)
        var = dev_b.var(axis=0, ddof=1)                  # (k,) bootstrap variance
        var = np.where(var > 0, var, np.nan)
        t = dev / np.sqrt(var)
        Tmax = np.nanmax(t)
        t_b = (dev_b - dev[None, :]) / np.sqrt(var)[None, :]
        Tmax_b = np.nanmax(t_b, axis=1)
        p = float(np.mean(Tmax_b >= Tmax))
        running = max(running, p)                         # MCS p-values are monotone
        worst_local = int(np.nanargmax(t))               # highest (relative) loss
        worst = names[idx[worst_local]]
        pvals[worst] = running
        if running > alpha:
            break
        elim_order.append(worst)
        alive.remove(idx[worst_local])
    for i in alive:                                      # survivors share p-value 1
        pvals.setdefault(names[i], 1.0)
    mcs = [k for k in names if pvals.get(k, 1.0) > alpha]
    return dict(mcs=mcs, pvals=pvals, elim_order=elim_order, mean_loss=mean_loss,
                n=n, block=block, alpha=alpha)


# --------------------------------------------------------------------------- #
#  smoke test                                                                  #
# --------------------------------------------------------------------------- #
if __name__ == '__main__':
    rng = np.random.default_rng(1)
    n = 400
    common = rng.standard_normal(n) ** 2                 # shared "difficulty" per origin
    # A best, B ~tied with A, C clearly worse, D worst
    LA = 1.00 * common + 0.10 * rng.standard_normal(n) ** 2
    LB = 1.01 * common + 0.10 * rng.standard_normal(n) ** 2
    LC = 1.25 * common + 0.10 * rng.standard_normal(n) ** 2
    LD = 1.60 * common + 0.10 * rng.standard_normal(n) ** 2
    losses = dict(A=LA, B=LB, C=LC, D=LD)
    print("== DM best vs rest (h=1) ==")
    best, means, rows = dm_best_vs_rest(losses, list(losses), h=1)
    print(f"best={best}  mean losses={ {k: round(v,3) for k,v in means.items()} }")
    for r in rows:
        print(f"  {best} vs {r['name']:2s}: gap={r['pct_gap']:+6.2f}%  "
              f"DM={r['dm']:+6.2f}  p={r['pval']:.4f}")
    print("== MCS (alpha=0.10) ==")
    mcs = model_confidence_set(losses, list(losses), alpha=0.10, h=1, seed=0)
    print(f"  MCS={mcs['mcs']}  block={mcs['block']}  n={mcs['n']}")
    print(f"  p-values={ {k: round(v,3) for k,v in mcs['pvals'].items()} }")
    print(f"  elimination order={mcs['elim_order']}")
    # expected: A,B in the set (tied); C,D eliminated; DM A-vs-C/D highly significant.
