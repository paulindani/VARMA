"""Beijing multi-station PM panel prep: cross-sectional CAUSAL imputation + 3yr/1yr split + obs mask.

Imputation: a missing station-hour (j, t) is filled with the mean of the OTHER stations observed at
the SAME hour t (a contemporaneous spatial mean). It uses no future information and no global/full-
sample statistics, so it is completely causal. A fully-missing hour (no station observed) falls back
to a causal forward-fill of the previous hour's cross-sectional mean.

Split: train = first 3 years (2013-03-01 .. 2016-02-29), test = final year (2016-03-01 .. 2017-02-28).
The boolean obs_mask (True = genuine observation) is retained so test MSE is scored ONLY on observed
cells, never on imputed ones.
"""
import numpy as np, pandas as pd

CSV = 'Data/beijing_air_multistation.csv'
SPLIT_DATE = '2016-03-01'                                   # 3 yr train / 1 yr test


def cross_sectional_impute(M):
    """M: (T, K) with NaN = missing. Returns imputed (T, K), obs_mask (T, K) bool, n_fully_missing_hours."""
    obs = np.isfinite(M)
    with np.errstate(invalid='ignore', divide='ignore'):
        hour_mean = np.nanmean(np.where(obs, M, np.nan), axis=1)        # mean of observed stations, per hour
    n_full = int(np.isnan(hour_mean).sum())                            # hours with every station missing
    hour_mean = pd.Series(hour_mean).ffill().bfill().to_numpy()        # causal ffill; bfill only for leading
    imp = M.copy()
    mi, mj = np.where(~obs)
    imp[mi, mj] = hour_mean[mi]                                        # each gap <- its hour's cross-section
    return imp, obs, n_full


def build(pollutant):
    df = pd.read_csv(CSV, usecols=['datetime', 'station', pollutant])
    piv = df.pivot(index='datetime', columns='station', values=pollutant)
    piv.index = pd.to_datetime(piv.index)
    piv = piv.sort_index()
    M = piv.to_numpy(dtype=float)
    imp, obs, n_full = cross_sectional_impute(M)
    split = int((piv.index < pd.Timestamp(SPLIT_DATE)).sum())
    return dict(data=imp, obs_mask=obs, raw=M, hours=piv.index,
                stations=np.array(list(piv.columns)), split=split, n_full=n_full)


def masked_mse(pred, true_raw, mask):
    """MSE over genuinely-observed cells only (mask True). true_raw may hold NaN at masked-out cells."""
    e = (pred - true_raw)[mask]
    return float(np.mean(e * e))


if __name__ == '__main__':
    for pol in ['PM2.5', 'PM10']:
        b = build(pol)
        imp, obs, sp, raw = b['data'], b['obs_mask'], b['split'], b['raw']
        T, K = imp.shape
        tr, te = slice(0, sp), slice(sp, T)
        print(f"=== {pol} ===")
        print(f"  panel {imp.shape}  (T={T} hrs, K={K} stations)  | split idx {sp} -> "
              f"train {sp} ({b['hours'][0].date()}..{b['hours'][sp-1].date()})  "
              f"test {T-sp} ({b['hours'][sp].date()}..{b['hours'][-1].date()})")
        print(f"  imputed cells: train {(~obs[tr]).sum():6} ({100*(~obs[tr]).mean():.2f}%)   "
              f"test {(~obs[te]).sum():5} ({100*(~obs[te]).mean():.2f}%)")
        print(f"  fully-missing hours (all {K} stations out): {b['n_full']}  ->  "
              f"{'imputation is PURELY cross-sectional (no temporal op at all)' if b['n_full']==0 else 'causal ffill fallback used for these'}")
        pred = np.empty_like(imp); pred[1:] = imp[:-1]; pred[0] = imp[0]      # persistence (uses imputed inputs)
        print(f"  [sanity] persistence 1-step, MASKED test MSE (observed cells only): {masked_mse(pred[te], raw[te], obs[te]):.2f}")
        fn = f"Data/beijing_{pol.replace('.', '').lower()}_imputed.npz"
        np.savez_compressed(fn, data=imp, obs_mask=obs, hours=b['hours'].values.astype('datetime64[s]'),
                            stations=b['stations'], split=sp)
        print(f"  saved {fn}\n")
