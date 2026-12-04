#!/usr/bin/env python3
"""
Plot pick-density histograms per component with mean +/- 2sigma.

Usage:
    python step2_plot_histograms.py [--config configs/geonat.yaml] [--tmax TMAX] [csv_file]

If no CSV is given, uses the default merged output from config.
"""

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

import config as cfg


def get_mean(periods, velocities):
    """Mean and std of velocity at each unique period."""
    uniq = np.unique(periods)
    mean = np.zeros(len(uniq))
    std = np.zeros(len(uniq))
    for i, p in enumerate(uniq):
        vals = velocities[periods == p]
        mean[i] = np.mean(vals)
        std[i] = np.std(vals)
    return uniq, mean, std


def plot_panel(picks, ax, bins, title='', dmax=None, std_mult=2):
    """Plot one histogram panel."""
    if len(picks) == 0:
        ax.text(0.5, 0.5, 'No picks', transform=ax.transAxes,
                ha='center', va='center')
        ax.set_title(title)
        return None

    per_uniq, gv_mean, gv_std = get_mean(
        picks.inst_period.values, picks.group_velocity.values)

    heatmap, xedges, yedges = np.histogram2d(
        picks.inst_period, picks.group_velocity, bins=bins)

    # Trim first bin
    heatmap = heatmap[1:, 1:]
    xedges = xedges[1:]
    yedges = yedges[1:]

    extent = [xedges[0], xedges[-1], yedges[0], yedges[-1]]

    kwargs = dict(extent=extent, origin='lower', cmap='nipy_spectral',
                  aspect='auto')
    if dmax:
        kwargs['vmin'] = 0
        kwargs['vmax'] = dmax
    im = ax.imshow(heatmap.T, **kwargs)

    ax.plot(per_uniq, gv_mean, 'w--', lw=2)
    ax.plot(per_uniq, gv_mean + std_mult * gv_std, 'w:', lw=1)
    ax.plot(per_uniq, gv_mean - std_mult * gv_std, 'w:', lw=1)

    ax.set(xlim=(xedges[0], xedges[-1]), ylim=(yedges[0], yedges[-1]))
    ax.xaxis.set_minor_locator(AutoMinorLocator(10))
    ax.yaxis.set_minor_locator(AutoMinorLocator(5))
    ax.tick_params(which='both', width=1)
    ax.tick_params(which='major', length=9)
    ax.tick_params(which='minor', length=5, color='k')
    ax.set_title(title, fontsize=10)
    return im


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('csv_file', nargs='?', default=None)
    parser.add_argument('--config', default=None,
                        help='Path to YAML config file')
    parser.add_argument('--tmax', type=float, default=None)
    parser.add_argument('--pick_method', default='argmax')
    parser.add_argument('--lag', default='sym')
    parser.add_argument('--score_thresh', type=float, default=0.5)
    args = parser.parse_args()

    if args.config:
        cfg.load_yaml(args.config)

    # Find the CSV
    if args.csv_file:
        csv_path = args.csv_file
    else:
        csv_path = os.path.join(
            cfg.OUTPUT_MERGED,
            f'CWT_snr{cfg.MERGE_SNR_THRESH}_dlambda{cfg.MERGE_DLAMBDA_THRESH}.csv')

    print(f'Reading: {csv_path}')
    picks = pd.read_csv(csv_path)
    print(f'Total picks: {len(picks)}')

    # Apply tmax filter
    Tmin = cfg.TMIN
    Tmax = args.tmax or 5.0
    vmin = cfg.VG_MIN
    vmax = cfg.VG_MAX + 0.01

    if args.tmax:
        picks = picks[picks.inst_period <= args.tmax]
        print(f'After tmax={args.tmax}: {len(picks)} picks')

    bins = [np.arange(Tmin, Tmax, cfg.DT_PERIOD),
            np.arange(vmin, vmax, cfg.DVEL)]

    # Components to plot
    comp_list = ['ZZ', 'ZR', 'RZ', 'RR', 'all4', 'ZZ-ZR', 'RR-RZ', 'TT']

    nrows = 4
    ncols = 2
    fig, axs = plt.subplots(nrows, ncols, figsize=(12, 14))

    for i, comp in enumerate(comp_list):
        row, col = divmod(i, ncols)
        ax = axs[row, col]

        sel = picks.copy()
        sel = sel[sel.component == comp]
        if 'pick_method' in sel.columns:
            sel = sel[sel.pick_method == args.pick_method]
        if 'score' in sel.columns:
            sel = sel[sel.score >= args.score_thresh]
        if 'lag' in sel.columns and comp not in ['all4']:
            sel = sel[sel.lag == args.lag]

        sel = sel[['inst_period', 'group_velocity']]

        im = plot_panel(sel, ax, bins, title='')
        ax.text(Tmin + 0.1, vmax - 0.15, comp, fontsize=11,
                fontweight='bold', backgroundcolor='w')
        ax.set_xlabel('Period (s)')
        ax.set_ylabel('Group velocity (km/s)')

        if im is not None:
            fig.colorbar(im, ax=ax, shrink=0.6, label='# picks')

    fig.suptitle(f'Pick density  ({args.pick_method}, lag={args.lag}, '
                 f'score>={args.score_thresh})', fontsize=13, fontweight='bold')
    fig.tight_layout()

    outfig = os.path.join(cfg.OUTPUT_MERGED, 'pick_histograms.png')
    fig.savefig(outfig, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {outfig}')

    # ── Distance-binned ZZ plot ─────────────────────────────────────────
    zz = picks[(picks.component == 'ZZ')]
    if 'pick_method' in zz.columns:
        zz = zz[zz.pick_method == args.pick_method]
    if 'lag' in zz.columns:
        zz = zz[zz.lag == args.lag]
    if 'distance' in zz.columns and len(zz) > 0:
        quartiles = zz.distance.quantile([0, 0.25, 0.5, 0.75, 1.0]).values
        fig2, axs2 = plt.subplots(2, 2, figsize=(12, 8))
        for iq in range(4):
            row, col = divmod(iq, 2)
            dlo, dhi = quartiles[iq], quartiles[iq + 1]
            sel = zz[(zz.distance >= dlo) & (zz.distance <= dhi)]
            sel = sel[['inst_period', 'group_velocity']]
            im = plot_panel(sel, axs2[row, col], bins,
                            title=f'd = {dlo:.2f}-{dhi:.2f} km  (n={len(sel)})')
            axs2[row, col].set_xlabel('Period (s)')
            axs2[row, col].set_ylabel('Group velocity (km/s)')
            if im is not None:
                fig2.colorbar(im, ax=axs2[row, col], shrink=0.6, label='# picks')

        fig2.suptitle('ZZ picks by distance quartile', fontsize=13,
                       fontweight='bold')
        fig2.tight_layout()
        outfig2 = os.path.join(cfg.OUTPUT_MERGED,
                               'pick_histograms_ZZ_by_distance.png')
        fig2.savefig(outfig2, dpi=200, bbox_inches='tight')
        plt.close(fig2)
        print(f'Saved: {outfig2}')


if __name__ == '__main__':
    main()
