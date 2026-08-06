"""Diebold-Mariano reporting for the rolling-forecast experiments.

Loads the PER-ORIGIN loss series that each orchestrator saves (Dominick's / Beijing / SG: `oloss` (n,H)
in the per-estimator checkpoints; synth: per-seed (n_seed,H) arrays in the results npz), runs the DM test
(forecast_tests.diebold_mariano, HLN-corrected, Newey-West HAC) per horizon, and prints + returns a
LaTeX results table.

REFERENCE (2026-07-28): the paper compares EVERY method against the JMAP estimator, so `ref` is the
fixed reference rather than the per-horizon winner --  Dominick's -> `varmax_jmap`, Beijing/SG ->
`sarma_jmap` (seasonal VARMA), synth -> `jmap`.  DEFAULT_REF resolves this per experiment; pass
ref=None to recover the old best-vs-each behaviour.  The DM statistics are also written INTO the
results npz (keys `dm_*`, see `dm_arrays`) so the table can be rebuilt without refitting.  Shared by all four experiments: call `dm_report.report_*(...)` from an
orchestrator after its run, or `python dm_report.py <experiment> <out.npz>` standalone."""
import os, glob, numpy as np
from . import forecast_tests as FT

_DISP = {  # estimator key -> LaTeX display name
    'varmax_jmap': 'VARMAX-JMAP', 'varmax_rls': 'VARMAX-RLS',
    'varma_jmap': 'VARMA-JMAP', 'varma_rls': 'VARMA-RLS',
    'jmap': 'VARMA-JMAP', 'rls': 'VARMA-RLS',
    'comp_armax': 'comp.\\ ARMAX', 'bigtime': 'sparse VARX', 'bigtime_var': 'sparse VAR',
    'bigtime_varma': 'sparse VARMA', 'varx': 'VARX', 'bvarx': 'BVARX', 'varcv': 'VAR',
    'arind': 'indep.\\ AR', 'bvar': 'BVAR', 'tmean': 'train-mean', 'stay': 'random walk', 'rw': 'random walk'}


DEFAULT_REF = {'dominicks': 'varmax_jmap', 'beijing': 'sarma_jmap',
               'singapore': 'sarma_jmap', 'sg': 'sarma_jmap', 'synth': 'jmap'}


def _pick_ref(losses, ref):
    """Resolve the reference key against what is actually present (tolerates naming drift)."""
    if ref is None or ref in losses:
        return ref
    for alt in (ref, ref.replace('varmax_', 'varma_'), ref.replace('varma_', 'varmax_'),
                'varmax_jmap', 'sarma_jmap', 'varma_jmap', 'jmap'):
        if alt in losses:
            print(f"[dm_report] reference '{ref}' absent; using '{alt}'")
            return alt
    print(f"[dm_report] reference '{ref}' absent and no fallback found -> best-vs-each")
    return None


def dm_vs_ref(losses, ref, H):
    """DM of the REFERENCE method against every other method, per horizon.
    Returns h(0-based) -> (ref, means{m}, rows{m: dict(pct_gap, dm, pval, n)}).
    Sign convention: pct_gap > 0 means the method is WORSE than the reference (higher mean loss);
    dm > 0 likewise means the reference has the lower loss."""
    out = {}
    for h in range(H):
        lh = {m: np.asarray(losses[m], float)[:, h] for m in losses}
        means = {k: float(np.nanmean(v)) for k, v in lh.items()}
        rows = {}
        for m in lh:
            if m == ref:
                continue
            r = FT.diebold_mariano(lh[m], lh[ref], h=h + 1, names=(m, ref))
            rows[m] = dict(name=m, pct_gap=100.0 * (means[m] - means[ref]) / means[ref],
                           dm=r['stat_hln'], pval=r['pval'], n=r['n'])
        out[h] = (ref, means, rows)
    return out


def dm_arrays(losses, H, ref):
    """DM results as flat numpy arrays for embedding in a results npz.
    Keys: dm_ref, dm_methods, dm_horizons, dm_mean_loss (M,H), dm_pct_gap (M,H),
          dm_stat (M,H), dm_pval (M,H), dm_n (M,H).  Reference row is 0/NaN by construction."""
    res = dm_vs_ref(losses, ref, H)
    meths = sorted(losses, key=lambda m: float(np.nanmean(losses[m])))
    A = lambda: np.full((len(meths), H), np.nan)
    mean_l, gap, stat, pval, nn = A(), A(), A(), A(), A()
    for j in range(H):
        _, means, rows = res[j]
        for i, m in enumerate(meths):
            mean_l[i, j] = means[m]
            if m == ref:
                gap[i, j] = 0.0
            else:
                gap[i, j] = rows[m]['pct_gap']; stat[i, j] = rows[m]['dm']
                pval[i, j] = rows[m]['pval'];   nn[i, j] = rows[m]['n']
    return dict(dm_ref=np.array(ref, dtype=object), dm_methods=np.array(meths, dtype=object),
                dm_horizons=np.arange(1, H + 1), dm_mean_loss=mean_l, dm_pct_gap=gap,
                dm_stat=stat, dm_pval=pval, dm_n=nn)


def save_dm_to_npz(out_npz, losses, H, ref):
    """MERGE the dm_* arrays into an existing results npz (keeps every other key)."""
    if not os.path.exists(out_npz):
        print(f"[dm_report] {out_npz} missing -- dm arrays not saved"); return None
    d = dict(np.load(out_npz, allow_pickle=True))
    d.update(dm_arrays(losses, H, ref))
    np.savez(out_npz, **d)
    print(f"[dm_report] merged dm_* arrays into {out_npz} (ref={ref})")
    return d


def _stars(p):
    return '$^{***}$' if p < 0.01 else ('$^{**}$' if p < 0.05 else ('$^{*}$' if p < 0.1 else ''))


def dm_perh(losses, H):
    """losses: {method: (n, H)} per-origin loss.  For each horizon h: the lowest-mean method + the DM
    best-vs-each result.  Returns dict h(0-based) -> (best, means{m: mean_h}, rows{name: dm-dict})."""
    out = {}
    for h in range(H):
        lh = {m: np.asarray(losses[m], float)[:, h] for m in losses}
        best, means, rows = FT.dm_best_vs_rest(lh, list(lh), h=h + 1)
        out[h] = (best, means, {r['name']: r for r in rows})
    return out


def latex_table(losses, H, order=None, label='tab:dm', caption='', col_h=None, mode='gap',
                ref=None):
    """DM table (also printed as text).  Rows = methods (ordered by overall mean loss, best first);
    columns = horizons.  best-vs-each per horizon.  Two cell formats:
      mode='gap'  (default): the per-horizon best shows `--` (the reference); every other method shows
                  its signed %-gap over that best with DM significance stars.  These are RELATIVE gaps,
                  so the table never clashes with the absolute MSEs of a companion results table.
      mode='mean': the absolute per-origin mean loss, best in \\textbf, others carrying stars.
    Returns the LaTeX table environment."""
    res = dm_vs_ref(losses, ref, H) if ref is not None else dm_perh(losses, H)
    order = order or sorted(losses, key=lambda m: float(np.nanmean(losses[m])))
    col_h = col_h or [h + 1 for h in range(H)]
    # ---- text summary ----
    _mode = f"vs {_DISP.get(ref, ref)}" if ref is not None else "best vs each"
    print(f"\n== Diebold-Mariano ({_mode}, per horizon; n={np.isfinite(np.asarray(losses[order[0]])[:,0]).sum()} origins) ==")
    for h in range(H):
        best, means, rows = res[h]
        tag = 'ref' if ref is not None else 'best'
        print(f"  h={h+1}: {tag}={_DISP.get(best,best)} (mean {means[best]:.4f})")
        for m in order:
            if m == best:
                continue
            r = rows[m]; g = 100.0 * (means[m] - means[best]) / means[best]
            sig = _stars(r['pval']).replace('$','').replace('^{','').replace('}','') or ' n.s.'
            print(f"      {_DISP.get(m,m):14s} {g:+7.2f}%  DM={r['dm']:+6.2f}  p={r['pval']:.4f} {sig}")
    # ---- LaTeX ----
    ncol = 'l' + 'c' * H
    lines = ['\\begin{table}[t]', '\\centering', f'\\caption{{{caption}}}', f'\\label{{{label}}}',
             f'\\begin{{tabular}}{{{ncol}}}', '\\toprule',
             'Method & ' + ' & '.join(f'$h={hh}$' for hh in col_h) + ' \\\\', '\\midrule']
    for m in order:
        cells = []
        for h in range(H):
            best, means, rows = res[h]
            if m == best:
                cells.append('--' if mode == 'gap' else f'\\textbf{{{means[m]:.3f}}}')
            elif mode == 'gap':
                g = 100.0 * (means[m] - means[best]) / means[best]
                star = _stars(rows[m]['pval']).replace('$', '')
                cells.append(f'$+{g:.1f}\\%{star}$')
            else:
                cells.append(f'{means[m]:.3f}{_stars(rows[m]["pval"])}')
        lines.append(f'{_DISP.get(m, m)} & ' + ' & '.join(cells) + ' \\\\')
    lines += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
    latex = '\n'.join(lines)
    return latex


# --------------------------------------------------------------------------- #
#  per-experiment loaders                                                       #
# --------------------------------------------------------------------------- #
def _load_ckpt_oloss(out_npz):
    """Load {est: oloss (n,H)} from every <out>_<est>_ckpt.npz that has an 'oloss' field."""
    pref = out_npz.replace('.npz', ''); losses = {}
    for f in sorted(glob.glob(pref + '_*_ckpt.npz')):
        d = dict(np.load(f, allow_pickle=True))
        if 'oloss' in d:
            est = str(d['est']) if 'est' in d else os.path.basename(f)[len(os.path.basename(pref)) + 1:-9]
            losses[est] = np.asarray(d['oloss'], float)
    return losses


def report_dominicks(out_npz='dominicks_basket7_full.npz', label='tab:dominicks_dm',
                     caption='', order=None, save_tex=True, ref='varmax_jmap', save_npz=True):
    """DM table for Dominick's (per-origin oloss in the per-estimator checkpoints).
    `ref` is the fixed comparison reference (default the VARMAX-JMAP estimator, per the paper);
    ref=None restores best-vs-each.  save_npz merges the dm_* arrays into out_npz."""
    losses = _load_ckpt_oloss(out_npz)
    if not losses:
        print(f"[dm_report] no oloss checkpoints for {out_npz}"); return None
    H = next(iter(losses.values())).shape[1]
    ref = _pick_ref(losses, ref)
    cap = caption or ('Diebold--Mariano test on Dominick\'s ($n=' + str(np.isfinite(next(iter(losses.values()))[:, 0]).sum())
                      + '$ rolling origins): each cell gives the percentage by which a model\'s mean per-origin '
                      'squared-error loss exceeds the per-horizon best (``--\'\', the column reference), with stars '
                      'marking the DM significance of best vs.\\ that method (HLN-corrected, Newey--West HAC). '
                      '$^{*}p<0.1$, $^{**}p<0.05$, $^{***}p<0.01$.')
    latex = latex_table(losses, H, order=order, label=label, caption=cap, ref=ref)
    if save_tex:
        tex = out_npz.replace('.npz', '_dm.tex'); open(tex, 'w').write(latex); print(f"\n[dm_report] wrote {tex}")
    if save_npz and ref is not None:
        save_dm_to_npz(out_npz, losses, H, ref)
    return latex


def report_rolling(out_npz, label='tab:dm', caption='', order=None, save_tex=True,
                   ref='sarma_jmap', save_npz=True):
    """DM table for the Beijing / SG rolling experiments (per-origin oloss in the checkpoints).
    Reference defaults to the SEASONAL VARMA JMAP fit, matching the paper."""
    return report_dominicks(out_npz, label=label, caption=caption, order=order, save_tex=save_tex,
                            ref=ref, save_npz=save_npz)


def report_synth(out_npz, d, T, label='tab:dm_synth', caption='', order=None, save_tex=False,
                 ref='jmap', save_npz=True):
    """DM table for one synth (d,T) cell over the seeds (per-seed (n_seed,H) oracle-relative MSE)."""
    z = dict(np.load(out_npz, allow_pickle=True))
    losses = {k[:-len(f'_d{d}_T{T}')]: np.asarray(z[k], float) for k in z
              if k.endswith(f'_d{d}_T{T}') and not k.startswith('dm_')   # a re-run must not ingest
              and np.asarray(z[k]).ndim == 2}                            # its own prior dm_* arrays
    losses = {k: v for k, v in losses.items() if not k.endswith('_time') and not k.endswith('_timecpu')}
    if not losses:
        print(f"[dm_report] no per-seed arrays for d={d} T={T} in {out_npz}"); return None
    H = next(iter(losses.values())).shape[1]
    ref = _pick_ref(losses, ref)
    cap = caption or (f'Diebold--Mariano over the {next(iter(losses.values())).shape[0]} synthetic seeds '
                      f'(d={d}, T={T}): \\%-gap in oracle-relative MSE over the per-horizon best (``--\'\'), '
                      f'with DM significance stars.')
    latex = latex_table(losses, H, order=order, label=label, caption=cap, ref=ref)
    if save_npz and ref is not None:                        # per-cell dm_* keys, suffixed d{d}_T{T}
        dd = dict(np.load(out_npz, allow_pickle=True))
        dd.update({f'{k}_d{d}_T{T}': v for k, v in dm_arrays(losses, H, ref).items()})
        np.savez(out_npz, **dd)
        print(f"[dm_report] merged dm_*_d{d}_T{T} into {out_npz} (ref={ref})")
    return latex


if __name__ == '__main__':
    import sys
    expt = sys.argv[1] if len(sys.argv) > 1 else 'dominicks'
    out = sys.argv[2] if len(sys.argv) > 2 else 'dominicks_basket7_full.npz'
    if expt == 'synth':
        print(report_synth(out, int(sys.argv[3]), int(sys.argv[4])))
    else:
        report_dominicks(out) if expt == 'dominicks' else report_rolling(out, label=f'tab:{expt}_dm')
