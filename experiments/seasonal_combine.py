"""Assemble the per-model checkpoints of a seasonal experiment into ONE results npz, then merge the
Diebold-Mariano arrays (referenced to the seasonal-VARMA JMAP fit) into it.

seasonal_rolling writes only `<out>_<model>_ckpt.npz` files -- it never creates `<out>` itself, so
dm_report had no file to merge its dm_* arrays into.  This produces the archival results file:
  perh_<model>   (H,)      per-horizon forecast MSE, equal-weight over test origins
  oloss_<model>  (n, H)    per-origin loss (the DM input)
  runtime_<model>          seconds
  models                   list, ordered by h=1
  dm_ref / dm_methods / dm_mean_loss / dm_pct_gap / dm_stat / dm_pval / dm_n

usage: python experiments/seasonal_combine.py <out.npz> [ref]
"""
import glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from varma import dm_report as DR

out = sys.argv[1]
ref = sys.argv[2] if len(sys.argv) > 2 else 'sarma_jmap'
pref = out.replace('.npz', '')
store, order = {}, []
for f in sorted(glob.glob(pref + '_*_ckpt.npz')):
    z = np.load(f, allow_pickle=True)
    if 'est' not in z.files or 'perh' not in z.files:
        continue
    est = str(z['est'])
    store[f'perh_{est}'] = np.asarray(z['perh'])
    if 'oloss' in z.files:
        store[f'oloss_{est}'] = np.asarray(z['oloss'])
    for k in ('runtime', 'n_windows'):
        if k in z.files:
            store[f'{k}_{est}'] = np.asarray(z[k])
    order.append((float(np.asarray(z['perh'])[0]), est))
order.sort()
store['models'] = np.array([e for _, e in order], dtype=object)
np.savez(out, **store)
print(f"[seasonal_combine] {out}: {len(order)} models -> {len(store)} keys")

losses = DR._load_ckpt_oloss(out)
if losses:
    H = next(iter(losses.values())).shape[1]
    r = DR._pick_ref(losses, ref)
    DR.save_dm_to_npz(out, losses, H, r)
    z = np.load(out, allow_pickle=True)
    print(f"  dm_ref={z['dm_ref']}  dm_pct_gap{z['dm_pct_gap'].shape}  "
          f"models ordered by h1: {list(z['dm_methods'])[:4]} ...")
