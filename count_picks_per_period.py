"""Count picks per period from the merged per-pick QC tables.

Columns: all_picks, group_QC_passed, group_after_MAD, phase_QC_passed,
phase_after_MAD. Rows are binned by CWT scale period (T_scale, default) or by
the nominal 0.1 s grid (--by nominal_period, the old binning).

Inputs:
  OUTPUT_MERGED/CWT_phase_qc_merged.csv           (step1: every pick)
  OUTPUT_MERGED/<mad_dir>/CWT_phase_qc_merged.csv (step5: QC + MAD passed)

Usage:
  python count_picks_per_period.py --config configs/geonat.yaml \
      [--component GLR0] [--lag sym] [--by T_scale] [--mad_dir mad2-2] [--out F]
"""
import argparse
import os

import pandas as pd

from cwt_picking import config as cfg
from step1_merge_picks import PHASE_QC_MERGED_NAME, read_merged


def count(path, comp, lag, by, cols):
    df = read_merged(path, keep=lambda d: (d.component == comp)
                     & ((d.lag == lag) if lag else True))
    if df is None:
        raise SystemExit(f'not found: {path}')
    per = df[by].round(4).rename('period_s')
    return pd.DataFrame({name: (df[c] == 1 if c else True)
                         for name, c in cols.items()}).groupby(per).sum()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default=None)
    p.add_argument('--component', default='GLR0')
    p.add_argument('--lag', default='sym',
                   help="pos/neg/sym; '' = all lags")
    p.add_argument('--by', default='T_scale',
                   choices=['T_scale', 'nominal_period'])
    p.add_argument('--mad_dir', default='mad2-2')
    p.add_argument('--out', default=None)
    a = p.parse_args()
    if a.config:
        cfg.load_yaml(a.config)

    raw = count(os.path.join(cfg.OUTPUT_MERGED, PHASE_QC_MERGED_NAME),
                a.component, a.lag, a.by,
                {'all_picks': None, 'group_QC_passed': 'group_ok',
                 'phase_QC_passed': 'phase_ok'})
    mad = count(os.path.join(cfg.OUTPUT_MERGED, a.mad_dir,
                             PHASE_QC_MERGED_NAME),
                a.component, a.lag, a.by,
                {'group_after_MAD': 'group_ok', 'phase_after_MAD': 'phase_ok'})
    out = raw.join(mad, how='left').fillna(0).astype(int)[
        ['all_picks', 'group_QC_passed', 'group_after_MAD',
         'phase_QC_passed', 'phase_after_MAD']]

    tag = 'scale' if a.by == 'T_scale' else 'nominal'
    f = a.out or os.path.join(cfg.OUTPUT_MERGED,
                              f'{a.component}_{a.lag or "all"}_picks_per_{tag}_period.csv')
    out.to_csv(f)
    print(out.to_string())
    print(f'wrote {f}')


if __name__ == '__main__':
    main()
