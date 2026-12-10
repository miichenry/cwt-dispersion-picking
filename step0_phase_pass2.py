#!/usr/bin/env python3
"""
Phase velocity pass 2: build median reference curve from pass-1 results,
then re-run phase measurement on all pairs using the reference.

Usage:
    python step0_phase_pass2.py --config configs/geonat.yaml [--from-group]

Default: build a data-driven median reference from the QC-passed phase
picks of pass 1, for pass 2, from the phase_components only
(--components, default PHASE_COMPONENTS, e.g. GLR0; never Love TT).

--from-group: build a first-guess reference with no model, from the group
picks alone (dispersion_csv/, e.g. a group-only run): median U(T) over
pairs, then c(T) by integrating group slowness, anchored at the longest
period with c = --ratio * U (phase_velocity.phase_from_group).
"""

import os
import glob
import argparse
import numpy as np
import pandas as pd

from cwt_picking import config as cfg
from cwt_picking.phase_velocity import build_reference_curve, phase_from_group


def main():
    parser = argparse.ArgumentParser(
        description='Build median phase-velocity reference from pass 1')
    parser.add_argument('--config', default=None,
                        help='Path to YAML config file')
    parser.add_argument('--from-group', action='store_true',
                        help='Build the reference from group picks only')
    parser.add_argument('--ratio', type=float, default=1.25,
                        help='c/U assumed at the longest period '
                             '(--from-group; legacy: 1.2-1.4)')
    parser.add_argument('--comp', default='ZZ',
                        help='Component for --from-group')
    parser.add_argument('--components', nargs='+', default=None,
                        help='Components whose QC-passed phase picks build '
                             'the pass-2 reference (default: '
                             'phase_components from the config)')
    parser.add_argument('--min-pairs', type=int, default=50,
                        help='Min pairs per period for --from-group (the '
                             'anchor is the longest period passing it)')
    args = parser.parse_args()
    if args.config:
        cfg.load_yaml(args.config)
    if args.components is None:
        args.components = list(cfg.PHASE_COMPONENTS)
    if args.from_group:
        return reference_from_group(args.ratio, args.comp, args.min_pairs)

    # Find all pass-1 phase CSVs
    phase_pattern = os.path.join(cfg.OUTPUT_PHASE, '*_phase.csv')
    phase_files = sorted(glob.glob(phase_pattern))
    print(f'Found {len(phase_files)} phase CSV files')

    if len(phase_files) == 0:
        print('No phase files found. Run pass 1 first.')
        return

    # Build the reference curve
    print(f'Components: {" ".join(args.components)}')
    c_ref = build_reference_curve(phase_files,
                                  min_pairs=cfg.PHASE_REF_MIN_PAIRS,
                                  components=args.components)

    # Save the reference curve
    ref_file = os.path.join(cfg.OUTPUT_ROOT, 'c_ref.dat')
    test_T = np.arange(cfg.TMIN, c_ref.x.max() + 0.01, 0.01) \
        if hasattr(c_ref, 'x') else np.array([])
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
            if 'phase_ok' in df.columns:
                valid &= df['phase_ok'].astype(bool)
            if 'component' in df.columns:
                valid &= df['component'].isin(args.components)
            all_T.extend(df.loc[valid, 'period'].values)
            all_c.extend(df.loc[valid, 'phase_velocity'].values)
        except Exception:
            continue

    print('\nPass 1 summary:')
    print(f'  QC-passed phase picks: {len(all_T)}')
    print(f'  Pairs with picks: {len(phase_files)}')
    print(f'\nReference saved to {ref_file}')
    print(f'Set phase_ref_file: {ref_file} in the YAML and re-run '
          '(pass 2)')


def reference_from_group(ratio, comp, min_pairs):
    """Median group curve over all pairs -> integrated phase reference.

    Far-field cut (qc_farfield[0] wavelengths) on the pair distance
    against the *median* wavelength T*U_med(T), not on the pick's own
    d/lambda = dist/(T*U): that one keeps only slow picks at long periods
    and biases the median low (GEONAT, 3 wl: 1.21 vs 1.82 km/s at 3 s).
    """
    files = sorted(glob.glob(os.path.join(cfg.OUTPUT_DISP, '*_group_all.csv')))
    print(f'Found {len(files)} group CSV files')
    cols = ['inst_period', 'group_velocity', 'snr_nbG', 'distance',
            'component', 'pick_method']
    parts, bad = [], 0
    for f in files:
        try:
            df = pd.read_csv(f, usecols=cols)
        except (ValueError, OSError, pd.errors.ParserError,
                pd.errors.EmptyDataError):
            bad += 1
            continue
        sel = ((df.component == comp) & (df.pick_method == 'argmax') &
               (df.snr_nbG >= cfg.QC_SNR_MIN))
        if sel.any():
            # one value per pair and period (median over lags)
            s = df[sel].groupby('inst_period').group_velocity.median()
            parts.append(pd.DataFrame({'T': s.index, 'U': s.values,
                                       'dist': df.distance.iloc[0]}))
    if bad:
        print(f'  skipped {bad} unreadable files')
    if not parts:
        print('No usable group picks.')
        return
    g = pd.concat(parts, ignore_index=True)
    ff = cfg.QC_FARFIELD[0]
    U_med = g.groupby('T').U.median()
    g = g[g.dist >= ff * g['T'] * U_med.reindex(g['T']).values]
    stats = g.groupby('T').U.agg(['median', 'count'])
    stats = stats[stats['count'] >= min_pairs]
    if len(stats) < 3:
        print('Too few periods with enough pairs.')
        return
    T = stats.index.values.astype(float)
    U = stats['median'].values
    T_out, c_out = phase_from_group(T, U, ratio * U[np.argmax(T)])

    ref_file = os.path.join(cfg.OUTPUT_ROOT, 'c_ref_from_group.dat')
    pd.DataFrame({'period': T_out, 'phase_velocity': c_out,
                  'group_velocity': U[np.argsort(T)],
                  'n_pairs': stats['count'].values[np.argsort(T)]}
                 ).to_csv(ref_file, index=False, float_format='%.4f')
    print(f'Reference curve written: {ref_file}')
    print(f'  {comp} argmax picks, snr >= {cfg.QC_SNR_MIN}, '
          f'dist >= {ff} median wavelengths, >= {min_pairs} pairs per period')
    U_s = U[np.argsort(T)]
    bad = c_out <= U_s
    if bad.any():
        print(f'  WARNING: c <= U at {bad.sum()} periods '
              f'({T_out[bad].min():.2f}-{T_out[bad].max():.2f} s); the '
              'QC c>U gate will reject phase there. Check --ratio.')
    print(f'  Band: {T_out.min():.2f} - {T_out.max():.2f} s, '
          f'c {c_out.min():.3f} - {c_out.max():.3f} km/s '
          f'(anchor c/U = {ratio} at {T_out.max():.2f} s)')
    print(f'Set phase_ref_file: {ref_file} in the YAML, run, then refine '
          'with step0 (no flag) for pass 2.')


if __name__ == '__main__':
    main()
