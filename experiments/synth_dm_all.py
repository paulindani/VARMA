"""Per-cell Diebold-Mariano for the synthetic campaign, referenced to JMAP.

Run AFTER synth_combine.py.  For every (dgp, d, T) cell it DM-tests each estimator against `jmap`
over the 8 seeds (paired per seed, per horizon) and merges the arrays into synth_<dgp>.npz as
dm_*_d{d}_T{T}.  The synthetic unit of observation is the SEED, not a rolling origin, so n=8 and the
test is low-powered by construction -- report it as indicative, not as the real-data DM.

usage: python synth_dm_all.py [dense sparse] [--dir .]
"""
import os, sys, numpy as np
from varma import dm_report as DR

args = [a for a in sys.argv[1:]]
D = '.'
if '--dir' in args:
    i = args.index('--dir'); D = args[i + 1]; args = args[:i] + args[i + 2:]
DGPS = args or ['dense', 'sparse']
_T = {10: [200, 400, 800], 20: [400, 800, 1600], 40: [800, 1600, 3200]}

for dgp in DGPS:
    f = os.path.join(D, f'synth_{dgp}.npz')
    if not os.path.exists(f):
        print(f"[synth_dm] {f} missing -- skipped"); continue
    for d in sorted(_T):
        for T in _T[d]:
            if not any(k.startswith('jmap_d%d_T%d' % (d, T)) for k in np.load(f, allow_pickle=True).files):
                continue
            print(f"\n########## {dgp}  d={d} T={T} ##########")
            try:
                DR.report_synth(f, d, T, label=f'tab:dm_synth_{dgp}_d{d}_T{T}', ref='jmap', save_npz=True)
            except Exception as e:
                print(f"  [synth_dm] d={d} T={T} failed: {type(e).__name__}: {e}")
    z = np.load(f, allow_pickle=True)
    print(f"\n[synth_dm] {f}: {sum(1 for k in z.files if k.startswith('dm_'))} dm_* keys")
