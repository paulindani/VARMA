"""Beijing O3 seasonal experiment on the general ridge API.
   STAGE=cvtest python seasonal_beijing.py      # CV(grid)+test for all models; ckpts saved per model
d=12 O3 stations, 4 windows (3yr train / 1yr test, March-aligned), log-deseason+trend, m=1024."""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '16')   # OpenBLAS builds cap at 64/128 threads; uncapped -> segfault on many-core hosts
os.environ.setdefault('OMP_NUM_THREADS', '4')
import numpy as np, pandas as pd
import seasonal_rolling as SR
import beijing_prep as BP

SMOKE = os.environ.get('SMOKE') == '1'


def load():
    df = pd.read_csv('Data/beijing_air_pollutants_2013_2019.csv', usecols=['datetime', 'station', 'O3'])
    df['datetime'] = pd.to_datetime(df['datetime'])
    piv = df.pivot_table(index='datetime', columns='station', values='O3')   # cols = alphabetical stations
    grid = pd.date_range('2013-03-01', '2020-01-01', freq='h', inclusive='left')
    raw = piv.reindex(grid).to_numpy(float)
    imp, obs, _ = BP.cross_sectional_impute(raw)
    return imp, pd.DatetimeIndex(grid), obs


def windows(hours):
    specs = [('2013-03-01', '2016-03-01', '2017-03-01'), ('2014-03-01', '2017-03-01', '2018-03-01'),
             ('2015-03-01', '2018-03-01', '2019-03-01'), ('2016-03-01', '2019-03-01', '2020-01-01')]
    if SMOKE:
        specs = [('2016-03-01', '2019-03-01', '2019-06-01')]   # 1 window, 3-month test
    return [(int(np.searchsorted(hours, pd.Timestamp(a))), int(np.searchsorted(hours, pd.Timestamp(b))),
             int(np.searchsorted(hours, pd.Timestamp(c)))) for a, b, c in specs]


grids = dict(
    sarma_p=[1, 2] if SMOKE else [1, 2, 3], varma_p=[12] if SMOKE else [12, 24], svar_p=[1, 2] if SMOKE else [1, 2, 3],
    so=[0.3] if SMOKE else [0.1, 0.3, 1.0], sdg=2.0,
    var_p=[24] if SMOKE else [24, 48, 96], var_vd=[64.0] if SMOKE else [8.0, 64.0, 512.0],
    var_vo=[0.003] if SMOKE else [0.03, 0.003, 0.0003], bvar_p=[24] if SMOKE else [24, 48, 96],
    car_p=[24] if SMOKE else [24, 48, 96, 168], car_rg=[0.1] if SMOKE else [1e-3, 1e-1, 1.0],
    carma_p=[24] if SMOKE else [24, 48])

cfg = dict(
    label='Beijing', out=os.environ.get('OUT', 'beijing_seasonal.npz'), load=load, windows=windows,
    s=24, m=64 if SMOKE else 1024, mcomp=64 if SMOKE else 512, val_days=30 if SMOKE else 219,   # 219/1096 ~ 20% of the 3-year window (was 274 ~ 25%)
    trend=True, logclip=1.0, cv_per_window=False, grids=grids,         # grid-CV once on W0, frozen across windows
    cv_maxiter=80 if SMOKE else 2000,
    models=[m for m in os.environ.get('MODELS', 'sarma_jmap,sarma_rls,varma_jmap,varma_rls,svar_jmap,svar_rls,var,bvar,comp_ar,comp_arma,bigtime,tmean,stay').split(',') if m],
    maxiter=200 if SMOKE else 2000, maxiter_c=200 if SMOKE else 2000, maxcor=100)

if __name__ == '__main__':
    SR.run(cfg, os.environ.get('STAGE', 'cvtest'))
