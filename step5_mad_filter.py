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
inputs, so step3 reads them with --merged_dir):
  CWT_phase_qc_merged.csv  QC-passed rows only; rejected picks get
                           group_ok/phase_ok = 0 and killer 'mad'
  CWT_export_merged.csv    all rows; rejected kept rows get kept = 0,
                           dropped_by = 'mad'

Usage:
    python step5_mad_filter.py --config configs/geonat.yaml
        [--mad_upper 2] [--mad_lower 2] [--min_count 10]
        [--qc_csv F] [--export_csv F] [--outdir D]
then
    python step3_post_plots.py --config configs/geonat.yaml --merged_dir mad2-2
"""
import argparse
import os
import time

import config as cfg
from quality_control import mad_keep
from step1_merge_picks import (merged_paths, read_merged,
                               PHASE_QC_MERGED_NAME, EXPORT_MERGED_NAME)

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
    args = p.parse_args()
    if args.config:
        cfg.load_yaml(args.config)
    paths = merged_paths()
    kw = dict(upper=args.mad_upper, lower=args.mad_lower,
              min_count=args.min_count)
    outdir = os.path.join(cfg.OUTPUT_MERGED, args.outdir or
                          f'mad{args.mad_lower:g}-{args.mad_upper:g}')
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
    print(f'Done in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
