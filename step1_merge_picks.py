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


def read_merged(path, keep=None, drop=(), chunksize=1_000_000, usecols=None):
    """Read a merged table in chunks, keeping rows where keep(df) is True.

    The merged GEONAT tables are tens of millions of rows; reading only
    the rows and columns a step needs keeps it in memory. `usecols` is
    passed to pandas (columns parsed at all), `drop` removes columns after.
    Returns None if `path` does not exist.
    """
    if not (path and os.path.exists(path)):
        return None
    parts = []
    for df in pd.read_csv(path, chunksize=chunksize, usecols=usecols):
        df = df.drop(columns=[c for c in drop if c in df.columns])
        if keep is not None:
            df = df[keep(df)]
        parts.append(df)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def merge_dir(directory, suffix, out_path, row_filter=None, label='',
              extra=None):
    """Append every <pair><suffix> file in `directory` to `out_path`.

    Streams: one pair in memory at a time (the GEONAT phase-QC table is
    ~20M rows, far beyond memory as one DataFrame). Adds pair / station1 /
    station2 columns, plus `extra(df)` if given. The first file fixes the
    column order; later files are reindexed to it. Files that cannot be
    parsed or hold no rows are skipped. Returns a stats dict (with 'rows'
    and the sums of any 0/1 columns listed in stats['sum_cols']).
    """
    files = sorted(glob.glob(os.path.join(directory, '*' + suffix)))
    stats = dict(found=len(files), merged=0, unreadable=0, empty=0,
                 filtered_out=0, rows=0, sums={})
    print(f'[{label}] {len(files)} files matching *{suffix} in {directory}')
    tmp = out_path + '.part'
    columns = None
    with open(tmp, 'w') as fout:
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
                print(f'  WARNING: could not read {fpath} '
                      f'({e.__class__.__name__}), skipping')
                continue
            if len(df) == 0:
                stats['empty'] += 1
                continue
            if row_filter is not None:
                try:
                    df = row_filter(df)
                except Exception as e:
                    stats['unreadable'] += 1
                    print(f'  WARNING: unexpected columns in {fpath} ({e}), '
                          f'skipping')
                    continue
                if len(df) == 0:
                    stats['filtered_out'] += 1
                    continue
            pair = os.path.basename(fpath)[:-len(suffix)]
            s1, s2 = split_pair(pair)
            df['pair'] = pair
            df['station1'] = s1
            df['station2'] = s2
            if extra is not None:
                extra(df)
            if columns is None:
                columns = list(df.columns)
                df.to_csv(fout, index=False)
            else:
                df.reindex(columns=columns).to_csv(fout, index=False,
                                                   header=False)
            stats['rows'] += len(df)
            for c in ('kept', 'group_ok', 'phase_ok'):
                if c in df.columns:
                    stats['sums'][c] = (stats['sums'].get(c, 0)
                                        + int(df[c].sum()))
            stats['merged'] += 1

    print(f'  merged {stats["merged"]}, unreadable {stats["unreadable"]}, '
          f'empty {stats["empty"]}'
          + (f', no rows after filter {stats["filtered_out"]}'
             if row_filter is not None else ''))
    if columns is None:
        os.remove(tmp)
        print(f'  [{label}] nothing to write ({out_path} not created)')
    else:
        os.replace(tmp, out_path)
        print(f'  [{label}] wrote {stats["rows"]} rows -> {out_path}')
    return stats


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
    st = merge_dir(cfg.OUTPUT_EXPORT, '_export.csv', out['export'],
                   label='export')
    if 'kept' in st['sums']:
        print(f'  export rows: {st["rows"]} ({st["sums"]["kept"]} kept)')

    # (b) per-pick QC table
    st = merge_dir(cfg.OUTPUT_PHASE, '_phase.csv', out['phase_qc'],
                   label='phase_qc')
    if {'group_ok', 'phase_ok'} <= set(st['sums']):
        print(f'  QC picks: {st["rows"]} (group_ok {st["sums"]["group_ok"]}, '
              f'phase_ok {st["sums"]["phase_ok"]})')

    # (c) raw group picks incl. product components (legacy table)
    def _snr_dlambda(df):
        return df.loc[(df.snr_nbG > cfg.MERGE_SNR_THRESH) &
                      (df.ratio_d_lambda > cfg.MERGE_DLAMBDA_THRESH)].copy()

    def _legacy_cols(df):
        # legacy column names used by downstream scripts
        df['stasrc'] = df['station1']
        df['starcv'] = df['station2']

    merge_dir(cfg.OUTPUT_DISP, '_group_all.csv', out['group'],
              row_filter=_snr_dlambda, label='group_raw', extra=_legacy_cols)

    print(f'Elapsed: {time.time() - t0:.1f} s')


if __name__ == '__main__':
    main()
