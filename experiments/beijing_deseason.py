"""Beijing PM preprocessing: log + per-station additive calendar deseasonalization, causal.

Two designs for the day-of-week and month effects:
  'cat'    : categorical dummies (piecewise-CONSTANT; the effect jumps at every month/day boundary).
  'interp' : continuous linear interpolation -- one value per month anchored at the month MIDPOINT and
             one per day-of-week anchored at NOON, linearly interpolated between consecutive anchors
             (tent/hat basis, periodic, leap-aware month lengths). Piecewise-LINEAR and C0-continuous,
             so NO artificial breaks at the month/day boundaries.
Hour-of-day stays 24 categorical dummies in both (data is hourly, so that step is at data resolution).
Per station: OLS on TRAIN + OBSERVED cells only, subtract the fitted mean from train and test with the
train coefficients, divide by the train residual SD. Causal (calendar features known a priori).
"""
import numpy as np, pandas as pd, warnings
from statsmodels.tsa.stattools import kpss
warnings.filterwarnings('ignore')

FLOOR = 1.0


def calendar_design(h):                                       # categorical (cat)
    mo = pd.get_dummies(h.month,     prefix='m', drop_first=True).astype(float).values
    dw = pd.get_dummies(h.dayofweek, prefix='d', drop_first=True).astype(float).values
    hr = pd.get_dummies(h.hour,      prefix='h', drop_first=True).astype(float).values
    X = np.column_stack([np.ones(len(h)), mo, dw, hr]); n = 1
    blk = {'month': slice(n, n + mo.shape[1])}; n += mo.shape[1]
    blk['dow'] = slice(n, n + dw.shape[1]); n += dw.shape[1]
    blk['hour'] = slice(n, n + hr.shape[1])
    return X, blk


def month_interp_design(h):                                   # T x 12 tent basis, knots at month midpoints
    yrs = range(int(h.year.min()) - 1, int(h.year.max()) + 2)
    anc = sorted(((pd.Timestamp(y, m, 1) + pd.Timedelta(hours=pd.Timestamp(y, m, 1).days_in_month * 12)).value, m)
                 for y in yrs for m in range(1, 13))
    at = np.array([a for a, _ in anc]); am = np.array([m for _, m in anc])
    tv = h.values.astype('datetime64[ns]').astype(np.int64)
    j = np.searchsorted(at, tv, side='right') - 1
    w = (tv - at[j]) / (at[j + 1] - at[j])
    X = np.zeros((len(h), 12)); r = np.arange(len(h))
    np.add.at(X, (r, am[j] - 1), 1 - w); np.add.at(X, (r, am[j + 1] - 1), w)
    return X


def dow_interp_design(h):                                     # T x 7 tent basis, knots at daily noons
    wk = (h.dayofweek.values * 24 + h.hour.values).astype(float)
    s = (wk - 12) % 168; seg = (s // 24).astype(int); frac = (s % 24) / 24.0
    X = np.zeros((len(h), 7)); r = np.arange(len(h))
    np.add.at(X, (r, seg % 7), 1 - frac); np.add.at(X, (r, (seg + 1) % 7), frac)
    return X


def calendar_design_interp(h):
    hr = pd.get_dummies(h.hour, prefix='h', drop_first=True).astype(float).values
    mo = month_interp_design(h); dw = dow_interp_design(h)
    X = np.column_stack([np.ones(len(h)), hr, mo, dw]); n = 1
    blk = {'hour': slice(n, n + hr.shape[1])}; n += hr.shape[1]
    blk['month'] = slice(n, n + 12); n += 12
    blk['dow'] = slice(n, n + 7)
    return X, blk


def calendar_design_fourier(h, Ka=4, Kw=3, Kd=6):            # smooth harmonics: annual / weekly / diurnal bands
    # NB: pushing these higher (e.g. 12/7/12) OVER-FITS the training seasonal cycle -> ~1.7% worse forecast
    hour = h.hour.values.astype(float); dow = h.dayofweek.values.astype(float)
    diy = np.where(np.asarray(h.is_leap_year), 366.0, 365.0)
    pa = 2 * np.pi * (h.dayofyear.values - 1 + hour / 24) / diy     # annual phase  (month-of-year effect)
    pw = 2 * np.pi * (dow * 24 + hour) / 168                        # weekly phase  (day-of-week effect)
    pd_ = 2 * np.pi * hour / 24                                     # diurnal phase (hour-of-day effect)
    harm = lambda p, K: np.column_stack([f(k * p) for k in range(1, K + 1) for f in (np.sin, np.cos)])
    a, w, di = harm(pa, Ka), harm(pw, Kw), harm(pd_, Kd)
    X = np.column_stack([np.ones(len(h)), a, w, di]); n = 1
    blk = {'month': slice(n, n + a.shape[1])}; n += a.shape[1]
    blk['dow'] = slice(n, n + w.shape[1]); n += w.shape[1]
    blk['hour'] = slice(n, n + di.shape[1])
    return X, blk


def deseason(pol, design='cat'):
    d = np.load(f'Data/beijing_{pol}_imputed.npz', allow_pickle=True)
    data, obs = d['data'], d['obs_mask']
    hours = pd.DatetimeIndex(d['hours']); split = int(d['split']); st = d['stations']
    T, K = data.shape
    logy = np.log(np.clip(data, FLOOR, None))
    if design == 'interp':    X, blk = calendar_design_interp(hours)
    elif design == 'fourier': X, blk = calendar_design_fourier(hours)
    else:                     X, blk = calendar_design(hours)
    tr = np.arange(T) < split
    resid = np.empty((T, K)); seasonal = np.empty((T, K)); betas = []; tsd = []
    for k in range(K):
        rows = tr & obs[:, k]                                  # train + observed only
        beta, *_ = np.linalg.lstsq(X[rows], logy[rows, k], rcond=None)
        seasonal[:, k] = X @ beta; resid[:, k] = logy[:, k] - seasonal[:, k]
        betas.append(beta); tsd.append(np.std(resid[tr, k]))
    tsd = np.array(tsd); betas = np.array(betas)
    return dict(data=data, resid=resid, resid_std=resid / tsd, seasonal=seasonal, obs=obs, hours=hours,
                split=split, stations=st, betas=betas, train_sd=tsd, X=X, blk=blk)


def per_metrics(series, h, mask):
    s = pd.Series(np.where(mask, series, np.nan), index=h)
    return (s.groupby(h.month).mean().std(), s.groupby(h.hour).mean().std(),
            s.groupby(h.month).std().max() / s.groupby(h.month).std().min())


def max_jump(r, which):                                       # median over stations of the max hourly jump (log) in a component
    comp = r['X'][:, r['blk'][which]] @ r['betas'][:, r['blk'][which]].T
    return float(np.median(np.abs(np.diff(comp, axis=0)).max(0)))


if __name__ == '__main__':
    for pol in ['pm25', 'pm10']:
        print(f"===== {pol.upper()} =====")
        for design in ['cat', 'interp', 'fourier']:
            r = deseason(pol, design=design); h = r['hours']; obs = r['obs']; sp = r['split']
            T, K = r['resid'].shape; tr = np.arange(T) < sp
            mo, hr, sdr = np.median([per_metrics(r['resid'][:, k], h, obs[:, k]) for k in range(K)], axis=0)
            sd_tr = np.median([r['resid'][tr & obs[:, k], k].std() for k in range(K)])
            kp = np.median([kpss(r['resid'][:, k], regression='c', nlags='auto')[1] for k in range(K)])
            mj, dj = max_jump(r, 'month'), max_jump(r, 'dow')
            print(f"  {design:7}: month-boundary jump {mj:.4f} log ({100*(np.exp(mj)-1):+.1f}% PM)  dow jump {dj:.4f} log "
                  f"| remainder mo-spread {mo:.4f}  train-SD {sd_tr:.4f}  SD-ratio {sdr:.2f}  KPSS {kp:.3f}")
            suf = {'interp': '_interp', 'fourier': '_fourier'}.get(design, '')
            np.savez_compressed(f'Data/beijing_{pol}_deseason{suf}.npz', resid=r['resid'], resid_std=r['resid_std'],
                                seasonal=r['seasonal'], obs_mask=r['obs'], hours=r['hours'].values.astype('datetime64[s]'),
                                stations=r['stations'], split=r['split'], betas=r['betas'], train_sd=r['train_sd'])
        print()
