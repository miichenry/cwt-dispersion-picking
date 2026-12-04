#!/usr/bin/env python3
"""
Merge the per-pair outputs of pick_dispersion.py into network-wide tables.

Writes three CSVs into OUTPUT_MERGED:

  CWT_export_merged.csv
      All <pair>_export.csv files (OUTPUT_EXPORT) concatenated: one median
      velocity per CWT period, kind = phase | group, with the kept flag and
      the dropped_by reason. This is the primary product for inversion
      (filter kept == 1). Extra columns: pair, station1, station2.

  CWT_phase_qc_merged.csv
      All <pair>_phase.csv files (OUTPUT_PHASE): every single-component pick
      (argmax + topology) with raw phase velocity and the QC verdict
      (group_ok, phase_ok, *_killer). Extra columns: pair, station1, station2.

  CWT_snr{MERGE_SNR_THRESH}_dlambda{MERGE_DLAMBDA_THRESH}.csv
      Legacy table: the raw group picks (<pair>_group_all.csv in OUTPUT_DISP)
      filtered on snr_nbG and ratio_d_lambda, with stasrc / starcv / pair
      columns. It is the only merged table that holds the product components
      (all4, ZZ-ZR, RR-RZ).

Unreadable or empty per-pair files are skipped and counted.

Usage:
    python step1_merge_picks.py [--config configs/geonat.yaml]
"""

import argparse
import glob
import os
import time

import pandas as pd

import config as cfg


EXPORT_MERGED_NAME = 'CWT_export_merged.csv'
PHASE_QC_MERGED_NAME = 'CWT_phase_qc_merged.csv'


def legacy_group_name():
    """File name of the merged raw-group table (kept for compatibility)."""
    return f'CWT_snr{cfg.MERGE_SNR_THRESH}_dlambda{cfg.MERGE_DLAMBDA_THRESH}.csv'


def merged_paths():
    """Return {'export', 'phase_qc', 'group'} -> merged CSV path."""
    return {
        'export': os.path.join(cfg.OUTPUT_MERGED, EXPORT_MERGED_NAME),
        'phase_qc': os.path.join(cfg.OUTPUT_MERGED, PHASE_QC_MERGED_NAME),
        'group': os.path.join(cfg.OUTPUT_MERGED, legacy_group_name()),
    }


def split_pair(pair):
    """'NET.STA1_NET.STA2' -> ('NET.STA1', 'NET.STA2'); (None, None) if not 2 parts."""
    parts = pair.split('_')
    if len(parts) == 2:
        return parts[0], parts[1]
    return None, None


def merge_dir(directory, suffix, row_filter=None, label=''):
    """Concatenate every <pair><suffix> file in `directory`.

    Adds pair / station1 / station2 columns. Returns (DataFrame or None,
    stats dict). Files that cannot be parsed or hold no rows are skipped.
    """
    files = sorted(glob.glob(os.path.join(directory, '*' + suffix)))
    stats = dict(found=len(files), merged=0, unreadable=0, empty=0,
                 filtered_out=0)
    print(f'[{label}] {len(files)} files matching *{suffix} in {directory}')
    dflist = []
    for k, fpath in enumerate(files):
        if k % 500 == 0 and k > 0:
            print(f'  {k}/{len(files)}')
        try:
            df = pd.read_csv(fpath)
        except pd.errors.EmptyDataError:
            stats['empty'] += 1
            continue
        except Exception as e:
            stats['unreadable'] += 1
            print(f'  WARNING: could not read {fpath} ({e.__class__.__name__}), skipping')
            continue
        if len(df) == 0:
            stats['empty'] += 1
            continue
        if row_filter is not None:
            try:
                df = row_filter(df)
            except Exception as e:
                stats['unreadable'] += 1
                print(f'  WARNING: unexpected columns in {fpath} ({e}), skipping')
                continue
            if len(df) == 0:
                stats['filtered_out'] += 1
                continue
        pair = os.path.basename(fpath)[:-len(suffix)]
        s1, s2 = split_pair(pair)
        df['pair'] = pair
        df['station1'] = s1
        df['station2'] = s2
        dflist.append(df)
        stats['merged'] += 1

    print(f'  merged {stats["merged"]}, unreadable {stats["unreadable"]}, '
          f'empty {stats["empty"]}'
          + (f', no rows after filter {stats["filtered_out"]}'
             if row_filter is not None else ''))
    if not dflist:
        return None, stats
    return pd.concat(dflist, ignore_index=True), stats


def _write(df, path, label):
    if df is None:
        print(f'  [{label}] nothing to write ({path} not created)')
        return
    df.to_csv(path, index=False)
    print(f'  [{label}] wrote {len(df)} rows -> {path}')


def main():
    parser = argparse.ArgumentParser(
        description='Merge per-pair export / phase-QC / group CSVs')
    parser.add_argument('--config', default=None,
                        help='Path to YAML config file')
    args = parser.parse_args()
    if args.config:
        cfg.load_yaml(args.config)

    t0 = time.time()
    os.makedirs(cfg.OUTPUT_MERGED, exist_ok=True)
    out = merged_paths()

    # (a) export curves: primary product for inversion
    exp, _ = merge_dir(cfg.OUTPUT_EXPORT, '_export.csv', label='export')
    if exp is not None:
        nk = int((exp.kept == 1).sum()) if 'kept' in exp.columns else len(exp)
        print(f'  export rows: {len(exp)} ({nk} kept)')
    _write(exp, out['export'], 'export')

    # (b) per-pick QC table
    qc, _ = merge_dir(cfg.OUTPUT_PHASE, '_phase.csv', label='phase_qc')
    if qc is not None and {'group_ok', 'phase_ok'} <= set(qc.columns):
        print(f'  QC picks: {len(qc)} (group_ok {int(qc.group_ok.sum())}, '
              f'phase_ok {int(qc.phase_ok.sum())})')
    _write(qc, out['phase_qc'], 'phase_qc')

    # (c) raw group picks incl. product components (legacy table)
    def _snr_dlambda(df):
        return df.loc[(df.snr_nbG > cfg.MERGE_SNR_THRESH) &
                      (df.ratio_d_lambda > cfg.MERGE_DLAMBDA_THRESH)]

    grp, _ = merge_dir(cfg.OUTPUT_DISP, '_group_all.csv',
                       row_filter=_snr_dlambda, label='group_raw')
    if grp is not None:
        # legacy column names used by downstream scripts
        grp['stasrc'] = grp['station1']
        grp['starcv'] = grp['station2']
    _write(grp, out['group'], 'group_raw')

    print(f'Elapsed: {time.time() - t0:.1f} s')


if __name__ == '__main__':
    main()
