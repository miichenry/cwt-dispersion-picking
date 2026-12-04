#!/usr/bin/env python3
"""
Merge all per-pair group-velocity CSVs into one table with QC filtering.

Usage:
    python step1_merge_picks.py [--config configs/geonat.yaml]
"""

import pandas as pd
import os
import glob
import argparse
import numpy as np
import time
import config as cfg


def main():
    parser = argparse.ArgumentParser(
        description='Merge per-pair group-velocity CSVs')
    parser.add_argument('--config', default=None,
                        help='Path to YAML config file')
    args = parser.parse_args()
    if args.config:
        cfg.load_yaml(args.config)

    t0 = time.time()

    # Input
    disp_pattern = os.path.join(cfg.OUTPUT_DISP, '*.csv')

    # Output
    os.makedirs(cfg.OUTPUT_MERGED, exist_ok=True)
    output_file = os.path.join(
        cfg.OUTPUT_MERGED,
        f'CWT_snr{cfg.MERGE_SNR_THRESH}_dlambda{cfg.MERGE_DLAMBDA_THRESH}.csv')

    # Get file list
    dispfiles = sorted(glob.glob(disp_pattern))
    print(f'Found {len(dispfiles)} CSV files')

    # Merge with QC
    dflist = []
    nfiles = len(dispfiles)
    for k, dfile in enumerate(dispfiles):
        if k % 500 == 0:
            print(f'  {k+1}/{nfiles}')
        try:
            df = pd.read_csv(dfile)
        except Exception:
            print(f'  WARNING: could not read {dfile}, skipping')
            continue

        # Extract station names from filename
        base = os.path.splitext(os.path.basename(dfile))[0]
        parts = base.split('_')
        if len(parts) >= 2:
            df['stasrc'] = parts[0]
            df['starcv'] = parts[1]

        # Apply QC
        df = df.loc[
            (df.snr_nbG > cfg.MERGE_SNR_THRESH) &
            (df.ratio_d_lambda > cfg.MERGE_DLAMBDA_THRESH), :]

        if len(df) > 0:
            dflist.append(df)

    if not dflist:
        print('No picks survived QC.')
    else:
        picks = pd.concat(dflist, ignore_index=True)
        picks.to_csv(output_file, index=False)
        print(f'\nMerged {len(picks)} picks from {len(dflist)} pairs')
        print(f'Output: {output_file}')

    print(f'Time: {time.time()-t0:.1f} s')


if __name__ == '__main__':
    main()
