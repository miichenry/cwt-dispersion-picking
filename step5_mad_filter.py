#!/usr/bin/env python3
"""
Median +/- MAD filter of the QC-passed picks and exported curves, across
all pairs at each period.

Inputs (written by step1_merge_picks.py, in OUTPUT_MERGED):
  CWT_phase_qc_merged.csv  per-pick QC table
  CWT_export_merged.csv    exported curves (one median per pair and period)

For every component, lag and pick method, at each nominal_period, a pick is
kept when its velocity lies in [median - mad_lower*MAD, median + mad_upper*MAD]
of all QC-passed picks there (MAD unscaled); periods with fewer than
--min_count picks are rejected. Done separately for group (group_ok == 1,
group_velocity) and phase (phase_ok == 1, phase_velocity). The kept export
rows are filtered the same way per kind, component and lag on `velocity`.

Outputs, in OUTPUT_MERGED/mad<lower>-<upper>/ (same names and columns as the
inputs):
  CWT_phase_qc_merged.csv  QC-passed rows only; rejected picks get
                           group_ok/phase_ok = 0 and killer 'mad'
  CWT_export_merged.csv    all rows; rejected kept rows get kept = 0,
                           dropped_by = 'mad'
  *_mad<lower>-<upper>.png the step3_post_plots.py figures drawn from these
                           two tables (product components from the
                           unfiltered raw table, which has no QC). Each has
                           a red 'POST-FILTER: median +/- X MAD' banner and
                           the _mad<lower>-<upper> suffix, so it can never
                           overwrite or be mistaken for an unfiltered one;
                           --outdir equal to OUTPUT_MERGED is refused.

Usage:
    python step5_mad_filter.py --config configs/geonat.yaml
        [--mad_upper 2] [--mad_lower 2] [--min_count 10]
        [--qc_csv F] [--export_csv F] [--outdir D] [--no_plots]
        [step3 options: --tmax 3.0 --lag sym --method argmax ...]
"""
import argparse
import os
import sys
import time

from cwt_picking import config as cfg
from step1_merge_picks import (merged_paths, read_merged,
                               PHASE_QC_MERGED_NAME, EXPORT_MERGED_NAME)
import step3_post_plots

def mad_keep(df, per_col, v_col, by=(), upper=2.0, lower=2.0, min_count=10):
    """Boolean Series: rows whose v_col is within [median - lower*MAD,
    median + upper*MAD] of the rows sharing the same `by` columns and
    per_col value (MAD unscaled). Groups with fewer than min_count rows are
    rejected (one pick has MAD 0 and would always pass)."""
    keys = [df[c] for c in by] + [df[per_col]]
    v = df[v_col]
    g = v.groupby(keys, dropna=False)
    med = g.transform('median')
    mad = (v - med).abs().groupby(keys, dropna=False).transform('median')
    return ((g.transform('size') >= min_count)
            & (v <= med + upper * mad) & (v >= med - lower * mad))


PICK_KEYS = ['component', 'lag', 'pick_method']
EXPORT_KEYS = ['kind', 'component', 'lag']


def filter_qc(qc, **kw):
    """Set group_ok / phase_ok to 0 (killer 'mad') for MAD outliers among
    the QC-passed picks. Returns the table and {kind: (kept, before)}."""
    stats = {}
    for kind in ('group', 'phase'):
        ok, killer = f'{kind}_ok', f'{kind}_killer'
        sel = qc[qc[ok] == 1]
        keep = mad_keep(sel, 'nominal_period', f'{kind}_velocity',
                        PICK_KEYS, **kw)
        bad = keep.index[~keep]
        qc.loc[bad, ok] = 0
        qc[killer] = qc[killer].astype(object)
        qc.loc[bad, killer] = 'mad'
        stats[kind] = (int(keep.sum()), len(sel))
    return qc, stats


def filter_export(ex, **kw):
    """kept = 0, dropped_by = 'mad' for MAD outliers among the kept rows."""
    sel = ex[ex.kept == 1]
    keep = mad_keep(sel, 'period', 'velocity', EXPORT_KEYS, **kw)
    bad = keep.index[~keep]
    ex.loc[bad, 'kept'] = 0
    ex['dropped_by'] = ex['dropped_by'].astype(object)
    ex.loc[bad, 'dropped_by'] = 'mad'
    return ex, (int(keep.sum()), len(sel))


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    p.add_argument('--config', default=None)
    p.add_argument('--mad_upper', type=float, default=2.0)
    p.add_argument('--mad_lower', type=float, default=2.0)
    p.add_argument('--min_count', type=int, default=10,
                   help='periods with fewer QC-passed picks are rejected')
    p.add_argument('--qc_csv', default=None)
    p.add_argument('--export_csv', default=None)
    p.add_argument('--outdir', default=None,
                   help='relative paths are under OUTPUT_MERGED '
                        '(default mad<lower>-<upper>)')
    p.add_argument('--no_plots', action='store_true',
                   help='write the filtered tables only, no step3 figures')
    args, step3_args = p.parse_known_args()
    if args.config:
        cfg.load_yaml(args.config)
    paths = merged_paths()
    kw = dict(upper=args.mad_upper, lower=args.mad_lower,
              min_count=args.min_count)
    mad_id = f'mad{args.mad_lower:g}-{args.mad_upper:g}'
    outdir = os.path.join(cfg.OUTPUT_MERGED, args.outdir or mad_id)
    # never write the filtered tables or figures over the unfiltered ones
    if os.path.realpath(outdir) == os.path.realpath(cfg.OUTPUT_MERGED):
        raise SystemExit(f'--outdir must not be OUTPUT_MERGED ({outdir})')
    os.makedirs(outdir, exist_ok=True)

    t0 = time.time()
    f = args.qc_csv or paths['phase_qc']
    qc = read_merged(f, keep=lambda d: (d.group_ok == 1) | (d.phase_ok == 1))
    if qc is None:
        raise SystemExit(f'QC table not found: {f}')
    print(f'Read {len(qc)} QC-passed rows from {f} ({time.time() - t0:.0f} s)')
    qc, st = filter_qc(qc, **kw)
    for kind, (n, n0) in st.items():
        print(f'  {kind}: {n} of {n0} picks kept')
    out = os.path.join(outdir, PHASE_QC_MERGED_NAME)
    qc[(qc.group_ok == 1) | (qc.phase_ok == 1)].to_csv(out, index=False)
    print(f'Wrote {out}')

    f = args.export_csv or paths['export']
    ex = read_merged(f)
    if ex is None:
        print(f'Export table not found, skipped: {f}')
    else:
        ex, (n, n0) = filter_export(ex, **kw)
        print(f'  export: {n} of {n0} kept rows kept')
        out = os.path.join(outdir, EXPORT_MERGED_NAME)
        ex.to_csv(out, index=False)
        print(f'Wrote {out}')
    print(f'Filtering done in {time.time() - t0:.0f} s')
    if args.no_plots:
        return
    del qc, ex

    # step3 figures from the filtered tables, written to outdir. The config
    # is already loaded (no --config passed on); the raw table for the
    # product components stays the unfiltered one in OUTPUT_MERGED.
    qc_out = os.path.join(outdir, PHASE_QC_MERGED_NAME)
    ex_out = os.path.join(outdir, EXPORT_MERGED_NAME)
    argv = ['step3_post_plots.py', '--qc_csv', qc_out]
    if os.path.exists(ex_out):
        argv += ['--export_csv', ex_out]
    band = (f'\u00b1 {args.mad_upper:g} MAD' if args.mad_upper == args.mad_lower
            else f'- {args.mad_lower:g} / + {args.mad_upper:g} MAD')
    tag = (f'POST-FILTER: median {band} per period across pairs '
           f'(MAD unscaled, min {args.min_count} picks)')
    # step5's tag and suffix come last so they win over any passed on
    argv += step3_args + ['--fig_tag', tag, '--fig_suffix', f'_{mad_id}',
                          paths['group']]
    cfg.OUTPUT_MERGED = outdir
    print('\n=== step3 figures on the MAD-filtered tables ===')
    sys.argv = argv
    step3_post_plots.main()


if __name__ == '__main__':
    main()
