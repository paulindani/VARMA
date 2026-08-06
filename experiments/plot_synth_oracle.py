"""Regenerate the synthetic oracle-relative figures (fig:synth_oracle in main_jmlr_v5.tex).

One PDF per (regime, d): horizon-averaged (h=1,2,3) oracle-relative forecast MSE vs training
length T, with RLS / JMAP / bigtime curves and the oracle (=1) dotted line.  Reads the campaign results synth_{dense,sparse}.npz (IW(I,d+4) prior, 8 seeds).
The training length now grows with the dimension, so each panel has its own T ladder.

  python plot_synth_oracle.py        # writes ../fig_synth_oracle_{,sparse_}d{10,20,40}.pdf
"""
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

HERE = os.path.dirname(os.path.abspath(__file__))
PAPER = os.path.dirname(HERE)                                   # paper root holds the .pdf the .tex includes
# Same default as the drivers (see experiments/config.sh): results live next to the code.  $RESULTS
# overrides it; the repo root is the last resort, for a run started by hand from there.
RES = os.environ.get('RESULTS') or os.path.join(HERE, 'results')
if not os.path.isdir(RES):
    RES = HERE
REGIMES = [('synth_dense.npz', '',       r'dense $(0.5,0.5)$'),
           ('synth_sparse.npz', 'sparse_', r'sparse $(0.5,0.2)$')]
T_BY_D = {10: [200, 400, 800], 20: [400, 800, 1600], 40: [800, 1600, 3200]}
HSET = slice(0, 3)                                              # horizon-average over h=1,2,3 (matches the tables)
STYLE = [('rls', 'RLS', 'C3', 'o'), ('jmap', 'JMAP', 'C0', 's'),
         ('bigtime', 'bigtime', 'C1', 'v')]


def cell(z, est, d, T):
    """Per-seed, horizon-averaged (h=1,2,3) oracle-relative MSE for one cell -> (nseed,).
    The campaign npz already stores oracle-relative values, so no division is needed here."""
    a = np.asarray(z[f'{est}_d{d}_T{T}'])
    if a.ndim == 1:                       # bigtime is stored as a single per-horizon row
        return np.array([float(np.nanmean(a[HSET]))])
    return np.nanmean(a[:, HSET], axis=1)


def main():
    for fn, tag, title in REGIMES:
        z = np.load(os.path.join(RES, fn), allow_pickle=True)
        for d in (10, 20, 40):
            Ts = T_BY_D[d]
            fig, ax = plt.subplots(figsize=(3.2, 2.7))
            for key, lab, c, mk in STYLE:
                if f'{key}_d{d}_T{Ts[0]}' not in z.files:
                    continue
                y, se = [], []
                for T in Ts:
                    r = cell(z, key, d, T)
                    y.append(float(np.nanmean(r)))
                    n = int(np.sum(np.isfinite(r)))
                    se.append(float(np.nanstd(r, ddof=1) / np.sqrt(n)) if n > 1 else 0.0)
                y = np.array(y); se = np.array(se)
                lo = np.minimum(se, y * 0.999)          # keep the lower whisker positive on a log axis
                ax.errorbar(Ts, y, yerr=[lo, se], marker=mk, color=c, label=lab,
                            lw=1.6, ms=5, capsize=2, elinewidth=1.0)
            ax.axhline(1.0, ls=':', color='0.4', lw=1.0)
            ax.set_xscale('log'); ax.set_yscale('log')
            ax.set_xticks(Ts); ax.set_xticklabels([str(t) for t in Ts])
            # log-scale minor ticks would add their own 3x10^2-style labels between (and on top of)
            # the explicit T labels above -- keep the ticks, drop their labels
            ax.xaxis.set_minor_formatter(mticker.NullFormatter())
            ax.xaxis.set_major_formatter(mticker.FixedFormatter([str(t) for t in Ts]))
            # same for y: the range is ~[1, 1.4], so scientific 1.3x10^0-style labels are noise;
            # print the plain numbers on both major and minor log ticks
            ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%g'))
            ax.yaxis.set_minor_formatter(mticker.FormatStrFormatter('%g'))
            ax.set_xlabel(r'$T$'); ax.set_ylabel(r'MSE / MSE$_{\mathrm{oracle}}$')
            ax.set_title(rf'{title}, $d={d}$', fontsize=9)
            ax.legend(fontsize=7, frameon=False, loc='upper right')
            ax.grid(True, which='both', ls='-', lw=0.3, alpha=0.3)
            fig.tight_layout(pad=0.4)
            out = os.path.join(PAPER, f'fig_synth_oracle_{tag}d{d}.pdf')
            fig.savefig(out); plt.close(fig)
            print('wrote', os.path.basename(out))


if __name__ == '__main__':
    main()
