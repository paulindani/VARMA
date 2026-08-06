import os, subprocess, zipfile, numpy as np, pandas as pd
DDIR = 'Data/dominicks'
BASE = 'https://www.chicagobooth.edu/-/media/enterprise/centers/kilts/datasets/dominicks-dataset/movement_csv-files/'
codes = ['ana','bat','ber','bjc','cer','che','cig','coo','cra','cso','did','fec','frd','fre',
         'frj','fsf','gro','lnd','oat','ptw','sdr','sha','sna','soa','tbr','tna','tpa','tti']  # rfj N/A
PANEL = os.path.join(DDIR, 'dominicks_weekly_panel.npz')

# Fast path: the shipped 28-category weekly panel is all the basket derivation needs, so by
# default the raw Kilts archives (~0.9 GB) are neither downloaded nor read.  Set FROM_RAW=1 to
# rebuild dominicks_weekly_panel.npz itself from the per-category movement files.
if os.environ.get('FROM_RAW') != '1' and os.path.exists(PANEL):
    _z = np.load(PANEL, allow_pickle=True)
    U = pd.DataFrame(_z['units'], index=_z['weeks'], columns=list(_z['codes']))
    D = pd.DataFrame(_z['dollars'], index=_z['weeks'], columns=list(_z['codes']))
    print(f"fast path: deriving baskets from existing {PANEL} (FROM_RAW=1 rebuilds it from the archives)")
else:
    units, dollars = {}, {}
    for i, c in enumerate(codes):
        zipname = f"w{c}_csv.zip" if c == 'ana' else f"w{c}.zip"
        zp = os.path.join(DDIR, zipname)
        if not os.path.exists(zp) or os.path.getsize(zp) < 100000:
            subprocess.run(['curl', '-sL', BASE + zipname, '-o', zp], check=True)
        with zipfile.ZipFile(zp) as z:
            nm = [n for n in z.namelist() if n.lower().endswith('.csv')][0]
            with z.open(nm) as f:
                df = pd.read_csv(f, usecols=['WEEK', 'MOVE', 'QTY', 'PRICE', 'OK'])
        df = df[(df['OK'] == 1) & (df['QTY'] > 0) & df['MOVE'].notna()]
        units[c] = df.groupby('WEEK')['MOVE'].sum()
        dollars[c] = (df['MOVE'] * df['PRICE'] / df['QTY']).groupby(df['WEEK']).sum()
        print(f"[{i+1}/28] {c}: weeks {int(units[c].index.min())}-{int(units[c].index.max())} "
              f"({len(units[c])}w) tot_units={units[c].sum():.3e}", flush=True)
    U = pd.DataFrame(units).reindex(range(1, 401))
    D = pd.DataFrame(dollars).reindex(range(1, 401))
    np.savez(os.path.join(DDIR, 'dominicks_weekly_panel.npz'),
             units=U.values.astype(float), dollars=D.values.astype(float),
             weeks=np.arange(1, 401), codes=np.array(codes))
    valid = U.notna().all(axis=1)
    print(f"\nPanel: {U.shape[1]} categories x {U.shape[0]} weeks (1..400)")
    print(f"common BALANCED block: {int(valid.sum())} weeks "
          f"({int(U.index[valid].min())}-{int(U.index[valid].max())})")
    starts = {c: int(U[c].first_valid_index()) for c in codes}
    print("latest-starting categories:", sorted(starts.items(), key=lambda kv: -kv[1])[:5])
    print("saved -> Data/dominicks/dominicks_weekly_panel.npz")

# --- Derived VARMAX panel: the paper's d=12 basket (weeks 1..399) ---
# Selection rule (mechanical): every food and drink category of the archive with
# fewer than 10% of weeks missing.  All twelve members are at or below 8.3%
# missing (cereal is the worst); every excluded food or drink category is
# missing at least 23.6% of its weeks (oatmeal 23.6%, beer 24.3%, frozen
# dinners 36.1% -- late collection starts, not scattered gaps).  Refrigerated
# juices is absent from the public archive altogether (rfj N/A above).  Any
# threshold between 9% and 23% selects the same set.
basket12 = ['cer', 'coo', 'bjc', 'che', 'cso', 'sna', 'cra',
            'fec', 'frj', 'tna', 'sdr', 'fre']
w = np.arange(1, 400)
np.savez(os.path.join(DDIR, 'dominicks_varmax_basket12.npz'),
         units=U.loc[w, basket12].values.astype(float),
         dollars=D.loc[w, basket12].values.astype(float),
         weeks=w, codes=np.array(basket12))
print(f"saved -> Data/dominicks/dominicks_varmax_basket12.npz ({len(basket12)} categories x {len(w)} weeks)")

# Smaller breakfast/snack-aisle subset kept for reference (used in earlier drafts).
basket7 = ['cer', 'coo', 'bjc', 'che', 'cso', 'sna', 'cra']
np.savez(os.path.join(DDIR, 'dominicks_varmax_basket7.npz'),
         units=U.loc[w, basket7].values.astype(float),
         dollars=D.loc[w, basket7].values.astype(float),
         weeks=w, codes=np.array(basket7))
print(f"saved -> Data/dominicks/dominicks_varmax_basket7.npz ({len(basket7)} categories x {len(w)} weeks)")
