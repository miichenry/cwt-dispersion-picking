#!/usr/bin/env python3
"""
Cycle-skip diagnostic for the phase velocities.

For a few periods, scatter phase velocity against inter-station distance and
overlay the branches a wrong 2*pi cycle count would produce:

    c_N(r) = 1 / (1/c0 + N*T/r),   N = +-1, +-2

around the median c0 at that period (N > 0: one cycle too many, slower;
N < 0: one cycle too few, faster). A cycle-skipped cluster follows one of
those curves, and they converge to c0 at large distance. The reference curve
value (cfg.PHASE_REF_FILE) is drawn as a horizontal line when available.

Data come from the merged tables of step1_merge_picks.py:
  --source picks  : CWT_phase_qc_merged.csv, phase_ok == 1, period = T_scale
                    (raw phase velocity, both pickers unless --pick_method)
  --source export : CWT_export_merged.csv, kind == phase, kept == 1
                    (Hankel-corrected medians)

Usage:
    python step4_phase_check.py --config configs/geonat.yaml
        [--periods 1 2 3 4] [--component GLR0] [--source picks|export]
        [--lag sym] [--pick_method all] [--tol 0.1]
"""

import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from cwt_picking import config as cfg
from step1_merge_picks import merged_paths, read_merged


def read_phase_ref(path):
    """Read a reference phase curve -> array [[period...], [c...]].

    Accepts whitespace/comma separated two-column text with '#' comments, or
    a CSV with a header containing period and phase_velocity columns.
    """
    with open(path) as f:
        lines = [ln.strip() for ln in f
                 if ln.strip() and not ln.lstrip().startswith('#')]
    if not lines:
        raise ValueError(f'empty reference file {path}')
    first = lines[0].replace(',', ' ').split()
    try:
        [float(x) for x in first[:2]]
        has_header = False
    except ValueError:
        has_header = True
    if has_header:
        df = pd.read_csv(path, comment='#')
        df.columns = [c.strip() for c in df.columns]
        tcol = 'period' if 'period' in df.columns else df.columns[0]
        ccol = ('phase_velocity' if 'phase_velocity' in df.columns
                else df.columns[1])
        T, c = df[tcol].values.astype(float), df[ccol].values.astype(float)
    else:
        arr = np.array([[float(x) for x in ln.replace(',', ' ').split()[:2]]
                        for ln in lines])
        T, c = arr[:, 0], arr[:, 1]
    order = np.argsort(T)
    return np.vstack([T[order], c[order]])


def branch(c0, T, r, N):
    """Phase velocity measured with an N-cycle error at distance r (km)."""
    with np.errstate(divide='ignore', invalid='ignore'):
        c = 1.0 / (1.0 / c0 + N * T / r)
    c[c <= 0] = np.nan
    return c


def load_data(source, comp, lag, method, qc_csv=None, export_csv=None):
    """Return DataFrame with columns period, c, distance (+ pair if known)."""
    paths = merged_paths()
    if source == 'picks':
        path = qc_csv or paths['phase_qc']
        df = read_merged(path, keep=lambda d: (d.phase_ok == 1) &
                         (d.component == comp),
                         drop=('group_killer', 'phase_killer'))
        if 'lag' in df.columns:
            df = df[df.lag == lag]
        if method != 'all':
            df = df[df.pick_method == method]
        out = pd.DataFrame({'period': df.T_scale.values,
                            'c': df.phase_velocity.values,
                            'distance': df.distance.values})
    else:
        path = export_csv or paths['export']
        df = pd.read_csv(path)
        df = df[(df.kind == 'phase') & (df.kept == 1) &
                (df.component == comp)]
        if 'lag' in df.columns:
            df = df[df.lag == lag]
        out = pd.DataFrame({'period': df.period.values,
                            'c': df.velocity.values,
                            'distance': df.distance.values})
    print(f'Read {path}: {len(out)} {comp} {source} rows (lag={lag})')
    return out.dropna()


def nearest_period(available, target, tol):
    """Nearest available period to target, or None if |dT|/target > tol."""
    if len(available) == 0:
        return None
    a = available[np.argmin(np.abs(available - target))]
    return a if abs(a - target) <= tol * target else None


def main():
    parser = argparse.ArgumentParser(description='Cycle-skip diagnostic')
    parser.add_argument('--config', default=None)
    parser.add_argument('--periods', type=float, nargs='+',
                        default=[1.0, 2.0, 3.0, 4.0])
    parser.add_argument('--component', default=None,
                        help='Default: GLR0 if it has phase rows, else ZZ')
    parser.add_argument('--source', choices=('picks', 'export'),
                        default='picks')
    parser.add_argument('--lag', default='sym')
    parser.add_argument('--pick_method', default='all',
                        help='argmax | topology | all (picks source only)')
    parser.add_argument('--tol', type=float, default=0.1,
                        help='Relative tolerance for matching a CWT period')
    parser.add_argument('--qc_csv', default=None)
    parser.add_argument('--export_csv', default=None)
    args = parser.parse_args()
    if args.config:
        cfg.load_yaml(args.config)

    auto = args.component is None
    if auto:
        args.component = 'GLR0'
    data = load_data(args.source, args.component, args.lag, args.pick_method,
                     args.qc_csv, args.export_csv)
    if auto and len(data) == 0:
        args.component = 'ZZ'
        data = load_data(args.source, 'ZZ', args.lag, args.pick_method,
                         args.qc_csv, args.export_csv)
    if len(data) == 0:
        raise SystemExit('No phase velocities to plot')
    # period columns are written with 3 decimals; round to group equal scales
    data['period'] = data.period.round(3)
    avail = np.unique(data.period.values)

    ref = None
    ref_file = getattr(cfg, 'PHASE_REF_FILE', None)
    if ref_file and os.path.exists(ref_file):
        try:
            ref = read_phase_ref(ref_file)
            print(f'Reference curve: {ref_file}')
        except Exception as e:
            print(f'Could not read reference {ref_file}: {e}')

    panels = []
    for Tt in args.periods:
        T = nearest_period(avail, Tt, args.tol)
        if T is None:
            print(f'T={Tt:g} s: no CWT period within {args.tol:.0%} -- skipped')
            continue
        panels.append((Tt, T, data[data.period == T]))
    if not panels:
        raise SystemExit('None of the requested periods are available')

    n = len(panels)
    ncols = min(n, 2)
    nrows = int(np.ceil(n / ncols))
    fig, axs = plt.subplots(nrows, ncols, figsize=(6.5 * ncols, 4.8 * nrows),
                            squeeze=False)
    rmax_all = data.distance.max()

    print(f'\n{"T_req":>6} {"T_used":>7} {"n":>6} {"median_c":>9} '
          f'{"c_ref":>7} {"frac_+-1":>9}')
    for k, (Tt, T, sub) in enumerate(panels):
        ax = axs.flat[k]
        r, c = sub.distance.values, sub.c.values
        c0 = np.median(c)
        rr = np.linspace(max(1e-3, 0.5 * r.min()), 1.05 * rmax_all, 400)

        # fraction of picks closer to a +-1 branch than to c0
        d0 = np.abs(c - c0)
        d1 = np.fmin(np.abs(c - branch(c0, T, r, 1)),
                     np.abs(c - branch(c0, T, r, -1)))
        d1 = np.where(np.isnan(d1), np.inf, d1)
        frac = np.mean(d1 < d0)

        cref = np.interp(T, ref[0], ref[1]) if ref is not None and \
            ref[0].min() <= T <= ref[0].max() else np.nan

        ax.scatter(r, c, s=8, alpha=0.5, color='C0', lw=0,
                   label=f'{args.source} (n={len(c)})')
        ax.axhline(c0, color='k', lw=1.5, label=f'median c0={c0:.2f}')
        styles = {1: ('C3', '-'), -1: ('C2', '-'),
                  2: ('C3', ':'), -2: ('C2', ':')}
        for N, (col, ls) in styles.items():
            ax.plot(rr, branch(c0, T, rr, N), color=col, ls=ls, lw=1.2,
                    label=f'N={N:+d}')
        if np.isfinite(cref):
            ax.axhline(cref, color='m', ls='--', lw=1.2,
                       label=f'reference {cref:.2f}')
        # one wavelength: below r = lambda the branches are ill-defined
        ax.axvline(c0 * T, color='0.6', ls='--', lw=0.8)

        lo, hi = np.percentile(c, [1, 99])
        span = max(hi - lo, 0.2 * c0)
        ax.set_ylim(max(0, lo - 0.5 * span), hi + 0.5 * span)
        ax.set_xlim(0, 1.05 * rmax_all)
        ax.set_xlabel('Inter-station distance (km)')
        ax.set_ylabel('Phase velocity (km/s)')
        ax.set_title(f'T = {T:.3f} s  (requested {Tt:g})  '
                     f'closer to N=+-1: {frac:.0%}', fontsize=10)
        ax.legend(fontsize=7, loc='upper right')
        ax.grid(alpha=0.3)

        print(f'{Tt:>6g} {T:>7.3f} {len(c):>6d} {c0:>9.3f} '
              f'{cref:>7.3f} {frac:>9.1%}')

    for k in range(n, nrows * ncols):
        axs.flat[k].set_visible(False)
    meth = f', {args.pick_method}' if args.source == 'picks' else ''
    fig.suptitle(f'{args.component} phase velocity vs distance: cycle-skip '
                 f'branches  ({args.source}{meth}, lag={args.lag})',
                 fontsize=12, fontweight='bold')
    fig.tight_layout()
    os.makedirs(cfg.OUTPUT_MERGED, exist_ok=True)
    out = os.path.join(cfg.OUTPUT_MERGED,
                       f'phase_cycle_skip_{args.component}_{args.source}.png')
    fig.savefig(out, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'\nSaved: {out}')


if __name__ == '__main__':
    main()
