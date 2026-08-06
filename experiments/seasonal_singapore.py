"""Singapore weather seasonal experiment on the general ridge API.
   STAGE=cvtest python seasonal_singapore.py     # CV(grid, frozen on W0)+test for all models; ckpts saved per model
d=11 hourly anomalies, 6 windows (years 2020-2025, 3yr train / 1yr test), calendar-deseason (no trend), m=1024."""
import os
for _v in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '16')   # OpenBLAS builds cap at 64/128 threads; uncapped -> segfault on many-core hosts
os.environ.setdefault('OMP_NUM_THREADS', '4')
import numpy as np, pandas as pd
import seasonal_rolling as SR

SMOKE = os.environ.get('SMOKE') == '1'
VARS = ['temperature_2m', 'relative_humidity_2m', 'dew_point_2m', 'precipitation', 'pressure_msl',
        'cloud_cover', 'u_wind', 'v_wind', 'wind_gusts_10m', 'shortwave_radiation', 'wind_speed']


def load():
    df = pd.read_csv('Data/singapore_weather_hourly_2000_2025.csv')
    df['time'] = pd.to_datetime(df['time'])
    df = df[df['time'] >= pd.Timestamp('2017-01-01')].reset_index(drop=True)
    spd = df['wind_speed_10m'].to_numpy(float); rad = np.deg2rad(df['wind_direction_10m'].to_numpy(float))
    df['u_wind'] = -spd * np.sin(rad); df['v_wind'] = -spd * np.cos(rad); df['wind_speed'] = spd
    M = df[VARS].to_numpy(float); hours = pd.DatetimeIndex(df['time'])
    return M, hours, np.ones_like(M, bool)


def windows(hours):
    years = [2020] if SMOKE else list(range(2020, 2026))
    out = []
    for y in years:
        lo = int(np.searchsorted(hours, pd.Timestamp(f'{y-3}-01-01')))
        sp = int(np.searchsorted(hours, pd.Timestamp(f'{y}-01-01')))
        en = int(np.searchsorted(hours, pd.Timestamp(f'{y}-04-01' if SMOKE else f'{y+1}-01-01')))
        out.append((lo, sp, en))
    return out


grids = dict(
    sarma_p=[1, 2] if SMOKE else [1, 2, 3, 4], varma_p=[12] if SMOKE else [12, 24, 36],
    svar_p=[1, 2] if SMOKE else [1, 2, 3, 4], so=[0.3] if SMOKE else [0.1, 0.3, 1.0], sdg=2.0,
    var_p=[24] if SMOKE else [24, 48, 96], var_vd=[64.0] if SMOKE else [8.0, 64.0, 512.0],
    var_vo=[0.003] if SMOKE else [0.03, 0.003, 0.0003], bvar_p=[24] if SMOKE else [24, 48, 96],
    car_p=[24] if SMOKE else [24, 48, 96, 168], car_rg=[0.1] if SMOKE else [1e-3, 1e-1, 1.0],
    carma_p=[24] if SMOKE else [24, 48])

cfg = dict(
    label='Singapore', out=os.environ.get('OUT', 'sg_seasonal.npz'), load=load, windows=windows,
    s=24, m=64 if SMOKE else 1024, mcomp=64 if SMOKE else 512, val_days=30 if SMOKE else 219,   # 219/1096 ~ 20% of the 3-year window (was 274 ~ 25%)
    trend=False, logclip=None, cv_per_window=False, grids=grids,       # grid-CV once on W0, frozen across windows
    cv_maxiter=80 if SMOKE else 2000,
    models=[m for m in os.environ.get('MODELS', 'sarma_jmap,sarma_rls,varma_jmap,varma_rls,svar_jmap,svar_rls,var,bvar,comp_ar,comp_arma,bigtime,tmean,stay').split(',') if m],
    maxiter=200 if SMOKE else 2000, maxiter_c=200 if SMOKE else 2000, maxcor=100)

if __name__ == '__main__':
    SR.run(cfg, os.environ.get('STAGE', 'cvtest'))
