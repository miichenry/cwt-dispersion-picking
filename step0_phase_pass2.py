#!/usr/bin/env python3
"""
Phase velocity pass 2: build median reference curve from pass-1 results,
then re-run phase measurement on all pairs using the reference.

Usage:
    python step0_phase_pass2.py [--config configs/geonat.yaml]

Run this after all SLURM tasks from pass 1 have finished.
"""

import os
import glob
import argparse
import numpy as np
import pandas as pd
from scipy.interpolate import interp1d

import config as cfg
from phase_velocity import build_reference_curve


def main():
    parser = argparse.ArgumentParser(
        description='Build median phase-velocity reference from pass 1')
    parser.add_argument('--config', default=None,
                        help='Path to YAML config file')
    args = parser.parse_args()
    if args.config:
        cfg.load_yaml(args.config)

    # Find all pass-1 phase CSVs
    phase_pattern = os.path.join(cfg.OUTPUT_PHASE, '*_phase.csv')
    phase_files = sorted(glob.glob(phase_pattern))
    print(f'Found {len(phase_files)} phase CSV files')

    if len(phase_files) == 0:
        print('No phase files found. Run pass 1 first.')
        return

    # Build the reference curve
    c_ref = build_reference_curve(phase_files,
                                  min_pairs=cfg.PHASE_REF_MIN_PAIRS)

    # Save the reference curve
    ref_file = os.path.join(cfg.OUTPUT_ROOT, 'c_ref.dat')
    test_T = np.arange(cfg.TMIN, 10.0, 0.01)
    test_c = np.array([float(c_ref(t)) for t in test_T])
    ok = np.isfinite(test_c)
    if ok.any():
        ref_df = pd.DataFrame({
            'period': test_T[ok],
            'phase_velocity': test_c[ok]
        })
        ref_df.to_csv(ref_file, index=False)
        print(f'Reference curve written: {ref_file}')
        print(f'  Band: {test_T[ok].min():.2f} - {test_T[ok].max():.2f} s')
        print(f'  c range: {test_c[ok].min():.3f} - {test_c[ok].max():.3f} km/s')
    else:
        print('WARNING: reference curve is all NaN')
        return

    # Print summary stats
    all_T, all_c = [], []
    for f in phase_files:
        try:
            df = pd.read_csv(f)
            valid = np.isfinite(df['phase_velocity']) & (df['phase_velocity'] > 0)
            all_T.extend(df.loc[valid, 'period'].values)
            all_c.extend(df.loc[valid, 'phase_velocity'].values)
        except Exception:
            continue

    print(f'\nPass 1 summary:')
    print(f'  Total phase picks: {len(all_T)}')
    print(f'  Pairs with picks: {len(phase_files)}')
    print(f'\nReference saved to {ref_file}')
    print(f'Set PHASE_REF_FILE = "{ref_file}" in config.py and re-run pass 1')
    print(f'to use the reference for branch resolution.')


if __name__ == '__main__':
    main()
