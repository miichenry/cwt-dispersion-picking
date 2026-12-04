#!/usr/bin/env python3
"""
Post-processing diagnostic plots for the CWT dispersion picking workflow.

Produces four types of figures from the merged pick CSV:
  1. Period-velocity density histograms per component
  2. Map view of velocity at fixed periods
  3. All dispersion curves overlaid, colored by distance
  4. Median + percentile envelope per component

Usage:
    python step3_post_plots.py --config configs/geonat.yaml [--tmax 3.0] [merged.csv]
"""

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
from obspy import read_inventory
import cartopy.crs as ccrs
import cartopy.io.img_tiles as cimgt

import config as cfg


# ============================================================================
# Helpers
# ============================================================================

def load_station_coords(stationxml_path):
    """Return dict {station_code: (lon, lat)} from a StationXML file."""
    inv = read_inventory(stationxml_path)
    coords = {}
    for net in inv:
        for sta in net:
            key = f'{net.code}.{sta.code}'
            coords[key] = (sta.longitude, sta.latitude)
    return coords


def midpoint(lon1, lat1, lon2, lat2):
    """Simple geographic midpoint (good enough for regional arrays)."""
    return 0.5 * (lon1 + lon2), 0.5 * (lat1 + lat2)


def filter_picks(picks, comp, lag='sym', method='argmax', score_thresh=0.0):
    """Standard pick filter for a given component."""
    sel = picks[picks.component == comp].copy()
    if 'lag' in sel.columns and comp not in ['all4']:
        sel = sel[sel.lag == lag]
    if 'pick_method' in sel.columns:
        sel = sel[sel.pick_method == method]
    if 'score' in sel.columns:
        sel = sel[sel.score >= score_thresh]
    return sel


# ============================================================================
# 1. Density histograms
# ============================================================================

def plot_histograms(picks, outdir, tmin, tmax, vmin, vmax, dt, dv,
                    lag='sym', method='argmax'):
    """Period-velocity density histograms per component."""
    comp_list = ['ZZ', 'ZR', 'RZ', 'RR', 'all4', 'ZZ-ZR', 'RR-RZ', 'TT']
    # coarsen velocity bins for plotting (avoid horizontal gaps)
    dv_plot = max(dv, 0.05)
    bins = [np.arange(tmin, tmax, dt), np.arange(vmin, vmax + dv_plot, dv_plot)]

    nrows, ncols = 4, 2
    fig, axs = plt.subplots(nrows, ncols, figsize=(12, 14))

    for i, comp in enumerate(comp_list):
        row, col = divmod(i, ncols)
        ax = axs[row, col]
        sel = filter_picks(picks, comp, lag=lag, method=method)

        if len(sel) == 0:
            ax.text(0.5, 0.5, f'{comp}\nNo picks', transform=ax.transAxes,
                    ha='center', va='center')
            continue

        per = sel.inst_period.values
        gv = sel.group_velocity.values
        heatmap, xe, ye = np.histogram2d(per, gv, bins=bins)
        # trim first bin
        heatmap, xe, ye = heatmap[1:, 1:], xe[1:], ye[1:]
        extent = [xe[0], xe[-1], ye[0], ye[-1]]

        im = ax.imshow(heatmap.T, extent=extent, origin='lower',
                       cmap='nipy_spectral', aspect='auto')
        fig.colorbar(im, ax=ax, shrink=0.6, label='# picks')

        # mean +/- 2 std
        uniq_T = np.unique(per)
        mean_v = np.array([np.mean(gv[per == t]) for t in uniq_T])
        std_v = np.array([np.std(gv[per == t]) for t in uniq_T])
        ax.plot(uniq_T, mean_v, 'w--', lw=1.5)
        ax.plot(uniq_T, mean_v + 2 * std_v, 'w:', lw=1)
        ax.plot(uniq_T, mean_v - 2 * std_v, 'w:', lw=1)

        ax.set(xlim=(xe[0], xe[-1]), ylim=(ye[0], ye[-1]))
        ax.text(0.03, 0.95, comp, transform=ax.transAxes, fontsize=11,
                fontweight='bold', va='top', backgroundcolor='w')
        ax.set_xlabel('Period (s)')
        ax.set_ylabel('Group velocity (km/s)')

    fig.suptitle(f'Pick density  ({method}, lag={lag})',
                 fontsize=13, fontweight='bold')
    fig.tight_layout()
    out = os.path.join(outdir, 'histograms_density.png')
    fig.savefig(out, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {out}')

    # Distance-binned ZZ
    zz = filter_picks(picks, 'ZZ', lag=lag, method=method)
    if 'distance' in zz.columns and len(zz) > 100:
        quartiles = zz.distance.quantile([0, 0.25, 0.5, 0.75, 1.0]).values
        fig2, axs2 = plt.subplots(2, 2, figsize=(12, 8))
        for iq in range(4):
            row, col = divmod(iq, 2)
            dlo, dhi = quartiles[iq], quartiles[iq + 1]
            sub = zz[(zz.distance >= dlo) & (zz.distance <= dhi)]
            ax = axs2[row, col]
            if len(sub) > 0:
                hm, xe, ye = np.histogram2d(
                    sub.inst_period.values, sub.group_velocity.values, bins=bins)
                hm, xe, ye = hm[1:, 1:], xe[1:], ye[1:]
                im = ax.imshow(hm.T, extent=[xe[0], xe[-1], ye[0], ye[-1]],
                               origin='lower', cmap='nipy_spectral', aspect='auto')
                fig2.colorbar(im, ax=ax, shrink=0.6, label='# picks')
            ax.set_title(f'd = {dlo:.1f}-{dhi:.1f} km  (n={len(sub)})')
            ax.set_xlabel('Period (s)')
            ax.set_ylabel('Group velocity (km/s)')
        fig2.suptitle('ZZ picks by distance quartile', fontsize=13,
                       fontweight='bold')
        fig2.tight_layout()
        out2 = os.path.join(outdir, 'histograms_ZZ_by_distance.png')
        fig2.savefig(out2, dpi=200, bbox_inches='tight')
        plt.close(fig2)
        print(f'Saved: {out2}')


# ============================================================================
# 2. Map view at fixed periods
# ============================================================================

def _get_map_extent(coords, margin=0.02):
    """Compute lon/lat extent from station coordinates with margin."""
    all_lons = [c[0] for c in coords.values()]
    all_lats = [c[1] for c in coords.values()]
    return [min(all_lons) - margin, max(all_lons) + margin,
            min(all_lats) - margin, max(all_lats) + margin]


def _collect_raypaths(sel, coords, vel_col):
    """Build arrays of raypath endpoints and median velocity per pair."""
    # group by pair, take median velocity
    if 'stasrc' not in sel.columns or 'starcv' not in sel.columns:
        return [], [], [], [], []
    grouped = sel.groupby(['stasrc', 'starcv'])[vel_col].median().reset_index()

    lon1, lat1, lon2, lat2, vals = [], [], [], [], []
    for _, r in grouped.iterrows():
        s1, s2 = r['stasrc'], r['starcv']
        if s1 in coords and s2 in coords:
            lon1.append(coords[s1][0])
            lat1.append(coords[s1][1])
            lon2.append(coords[s2][0])
            lat2.append(coords[s2][1])
            vals.append(r[vel_col])

    return (np.array(lon1), np.array(lat1),
            np.array(lon2), np.array(lat2), np.array(vals))


def _setup_map_panel(ax, tile, extent):
    """Configure one cartopy map panel with tile background."""
    ax.set_extent(extent, crs=ccrs.Geodetic())
    try:
        ax.add_image(tile, 10, interpolation='spline36', alpha=0.6)
    except Exception:
        pass
    # simple gridlines without labels (avoids garbled text on older cartopy)
    ax.gridlines(draw_labels=False, alpha=0.3, linewidth=0.5)


def plot_map_view(picks, coords, outdir, periods, comp='ZZ',
                  lag='sym', method='argmax', vel_col='group_velocity'):
    """Raypath map of velocity at fixed periods, 2x3 cartopy layout.

    Two figures:
      1. All raypaths with semi-transparent coloring
      2. Outlier raypaths only (> 1 std from period mean)
    """
    from matplotlib.collections import LineCollection

    sel = filter_picks(picks, comp, lag=lag, method=method)
    if len(sel) == 0 or not coords:
        print('Map view: no picks or no station coordinates, skipping')
        return

    extent = _get_map_extent(coords)
    url = ('https://server.arcgisonline.com/ArcGIS/rest/services/'
           'World_Topo_Map/MapServer/tile/{z}/{y}/{x}.jpg')
    tile = cimgt.GoogleTiles(url=url)
    geodetic = ccrs.Geodetic()

    # --- Figure 1: all raypaths ---
    nrows, ncols = 2, 3
    fig, axes = plt.subplots(
        nrows, ncols, figsize=(18, 11),
        subplot_kw={'projection': tile.crs})

    for ip, T in enumerate(periods):
        if ip >= nrows * ncols:
            break
        row, col = divmod(ip, ncols)
        ax = axes[row, col]
        _setup_map_panel(ax, tile, extent)

        dt_half = cfg.DT_PERIOD * 0.6
        sub = sel[(sel.inst_period >= T - dt_half) &
                  (sel.inst_period <= T + dt_half)]

        if len(sub) == 0:
            ax.text(0.5, 0.5, f'T={T:.1f} s\nNo picks',
                    transform=ax.transAxes, ha='center', va='center',
                    fontsize=11)
            continue

        lo1, la1, lo2, la2, vals = _collect_raypaths(sub, coords, vel_col)
        if len(vals) == 0:
            ax.text(0.5, 0.5, f'T={T:.1f} s\nNo coords',
                    transform=ax.transAxes, ha='center', va='center')
            continue

        vlo, vhi = np.percentile(vals, [5, 95])
        cmap = plt.cm.RdYlBu
        norm = plt.Normalize(vlo, vhi)

        # draw raypaths as a LineCollection for speed
        segments = []
        colors = []
        for i in range(len(vals)):
            # transform endpoints to map projection
            p1 = ax.projection.transform_point(lo1[i], la1[i], geodetic)
            p2 = ax.projection.transform_point(lo2[i], la2[i], geodetic)
            segments.append([p1, p2])
            colors.append(cmap(norm(vals[i])))

        lc = LineCollection(segments, colors=colors, linewidths=0.3,
                            alpha=0.15)
        ax.add_collection(lc)

        # colorbar via ScalarMappable
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        fig.colorbar(sm, ax=ax, shrink=0.7, pad=0.02,
                     label=f'{vel_col} (km/s)')
        ax.set_title(f'T = {T:.1f} s  (n={len(vals)} pairs)', fontsize=11)

    for ip in range(len(periods), nrows * ncols):
        row, col = divmod(ip, ncols)
        axes[row, col].set_visible(False)

    fig.suptitle(f'{comp} {vel_col} raypaths  ({method}, lag={lag})',
                 fontsize=14, fontweight='bold')
    fig.subplots_adjust(wspace=0.3, hspace=0.25, top=0.93)
    out = os.path.join(outdir, f'map_{comp}_{vel_col}.png')
    fig.savefig(out, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {out}')

    # --- Figure 2: outlier raypaths only (> 1 std from mean) ---
    fig2, axes2 = plt.subplots(
        nrows, ncols, figsize=(18, 11),
        subplot_kw={'projection': tile.crs})

    for ip, T in enumerate(periods):
        if ip >= nrows * ncols:
            break
        row, col = divmod(ip, ncols)
        ax = axes2[row, col]
        _setup_map_panel(ax, tile, extent)

        dt_half = cfg.DT_PERIOD * 0.6
        sub = sel[(sel.inst_period >= T - dt_half) &
                  (sel.inst_period <= T + dt_half)]

        if len(sub) == 0:
            ax.text(0.5, 0.5, f'T={T:.1f} s\nNo picks',
                    transform=ax.transAxes, ha='center', va='center',
                    fontsize=11)
            continue

        lo1, la1, lo2, la2, vals = _collect_raypaths(sub, coords, vel_col)
        if len(vals) == 0:
            continue

        vmean = np.mean(vals)
        vstd = np.std(vals)
        outlier = np.abs(vals - vmean) > vstd

        if not outlier.any():
            ax.set_title(f'T = {T:.1f} s  (no outliers)', fontsize=11)
            continue

        vlo, vhi = np.percentile(vals, [5, 95])
        cmap = plt.cm.RdYlBu
        norm = plt.Normalize(vlo, vhi)

        # grey background for non-outliers
        seg_bg, seg_out, col_out = [], [], []
        for i in range(len(vals)):
            p1 = ax.projection.transform_point(lo1[i], la1[i], geodetic)
            p2 = ax.projection.transform_point(lo2[i], la2[i], geodetic)
            if outlier[i]:
                seg_out.append([p1, p2])
                col_out.append(cmap(norm(vals[i])))
            else:
                seg_bg.append([p1, p2])

        if seg_bg:
            lc_bg = LineCollection(seg_bg, colors='0.8', linewidths=0.2,
                                   alpha=0.1)
            ax.add_collection(lc_bg)

        lc_out = LineCollection(seg_out, colors=col_out, linewidths=0.6,
                                alpha=0.5)
        ax.add_collection(lc_out)

        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        fig2.colorbar(sm, ax=ax, shrink=0.7, pad=0.02,
                      label=f'{vel_col} (km/s)')
        n_out = int(outlier.sum())
        ax.set_title(f'T = {T:.1f} s  ({n_out}/{len(vals)} outliers)',
                     fontsize=11)

    for ip in range(len(periods), nrows * ncols):
        row, col = divmod(ip, ncols)
        axes2[row, col].set_visible(False)

    fig2.suptitle(f'{comp} {vel_col} outlier raypaths (>1 std)  '
                  f'({method}, lag={lag})',
                  fontsize=14, fontweight='bold')
    fig2.subplots_adjust(wspace=0.3, hspace=0.25, top=0.93)
    out2 = os.path.join(outdir, f'map_{comp}_{vel_col}_outliers.png')
    fig2.savefig(out2, dpi=200, bbox_inches='tight')
    plt.close(fig2)
    print(f'Saved: {out2}')


# ============================================================================
# 3. All curves overlaid, colored by distance
# ============================================================================

def plot_curves_overlaid(picks, outdir, comps=('ZZ', 'TT'),
                         lag='sym', method='argmax', max_curves=5000):
    """All dispersion curves on one plot per component, colored by distance."""
    for comp in comps:
        sel = filter_picks(picks, comp, lag=lag, method=method)
        if len(sel) == 0:
            continue

        # group by pair
        if 'stasrc' not in sel.columns or 'starcv' not in sel.columns:
            sel['pair'] = 'unknown'
        else:
            sel['pair'] = sel.stasrc + '_' + sel.starcv

        pairs = sel.pair.unique()
        if len(pairs) > max_curves:
            pairs = np.random.choice(pairs, max_curves, replace=False)

        fig, ax = plt.subplots(figsize=(10, 6))

        # collect distances for colormap
        pair_dist = {}
        for p in pairs:
            sub = sel[sel.pair == p]
            if 'distance' in sub.columns:
                pair_dist[p] = sub.distance.iloc[0]
            else:
                pair_dist[p] = 0

        dists = np.array([pair_dist[p] for p in pairs])
        if dists.max() > dists.min():
            norm = plt.Normalize(dists.min(), dists.max())
        else:
            norm = plt.Normalize(0, 1)
        cmap = plt.cm.viridis

        for p in pairs:
            sub = sel[sel.pair == p].sort_values('inst_period')
            d = pair_dist[p]
            ax.plot(sub.inst_period, sub.group_velocity,
                    color=cmap(norm(d)), lw=0.3, alpha=0.4)

        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        fig.colorbar(sm, ax=ax, label='Distance (km)', shrink=0.8)

        ax.set_xlabel('Period (s)')
        ax.set_ylabel('Group velocity (km/s)')
        ax.set_title(f'{comp}  ({method}, lag={lag})  '
                     f'{len(pairs)} pairs', fontsize=12)
        ax.xaxis.set_minor_locator(AutoMinorLocator())
        ax.yaxis.set_minor_locator(AutoMinorLocator())

        fig.tight_layout()
        out = os.path.join(outdir, f'curves_overlaid_{comp}.png')
        fig.savefig(out, dpi=200, bbox_inches='tight')
        plt.close(fig)
        print(f'Saved: {out}')


# ============================================================================
# 4. Median + percentile envelope
# ============================================================================

def plot_median_envelope(picks, outdir, comps=('ZZ', 'RR', 'TT', 'ZZ-ZR', 'RR-RZ'),
                         lag='sym', method='argmax'):
    """Median curve with 5th/95th percentile shading, all components together."""
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.tab10(np.linspace(0, 1, len(comps)))

    for comp, color in zip(comps, colors):
        sel = filter_picks(picks, comp, lag=lag, method=method)
        if len(sel) == 0:
            continue

        per = sel.inst_period.values
        gv = sel.group_velocity.values
        uniq_T = np.sort(np.unique(per))

        median_v = np.array([np.median(gv[per == t]) for t in uniq_T])
        p5 = np.array([np.percentile(gv[per == t], 5) for t in uniq_T])
        p95 = np.array([np.percentile(gv[per == t], 95) for t in uniq_T])
        count = np.array([np.sum(per == t) for t in uniq_T])

        # only show periods with enough picks
        ok = count >= 10
        if not ok.any():
            continue

        ax.plot(uniq_T[ok], median_v[ok], color=color, lw=2, label=comp)
        ax.fill_between(uniq_T[ok], p5[ok], p95[ok],
                        color=color, alpha=0.15)

    ax.set_xlabel('Period (s)')
    ax.set_ylabel('Group velocity (km/s)')
    ax.set_title(f'Median + 5th/95th percentile  ({method}, lag={lag})',
                 fontsize=12)
    ax.legend(fontsize=9)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())

    fig.tight_layout()
    out = os.path.join(outdir, 'median_envelope.png')
    fig.savefig(out, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {out}')


# ============================================================================
# Main
# ============================================================================

def main():
    parser = argparse.ArgumentParser(
        description='Post-processing diagnostic plots')
    parser.add_argument('csv_file', nargs='?', default=None,
                        help='Merged CSV file (default: from config)')
    parser.add_argument('--config', default=None,
                        help='Path to YAML config file')
    parser.add_argument('--tmax', type=float, default=None,
                        help='Maximum period to plot')
    parser.add_argument('--lag', default='sym')
    parser.add_argument('--method', default='argmax')
    parser.add_argument('--map_periods', type=float, nargs='+',
                        default=None,
                        help='Periods for map view (default: auto)')
    args = parser.parse_args()

    if args.config:
        cfg.load_yaml(args.config)

    # Load merged CSV
    if args.csv_file:
        csv_path = args.csv_file
    else:
        csv_path = os.path.join(
            cfg.OUTPUT_MERGED,
            f'CWT_snr{cfg.MERGE_SNR_THRESH}_dlambda{cfg.MERGE_DLAMBDA_THRESH}.csv')

    print(f'Reading: {csv_path}')
    picks = pd.read_csv(csv_path)
    print(f'Total picks: {len(picks)}')

    if args.tmax:
        picks = picks[picks.inst_period <= args.tmax]
        print(f'After tmax={args.tmax}: {len(picks)} picks')

    outdir = cfg.OUTPUT_MERGED
    os.makedirs(outdir, exist_ok=True)

    tmin = cfg.TMIN
    tmax = args.tmax or picks.inst_period.max() + 0.1
    vmin = cfg.VG_MIN
    vmax = cfg.VG_MAX

    # 1. Density histograms
    print('\n--- Density histograms ---')
    plot_histograms(picks, outdir, tmin, tmax, vmin, vmax,
                    dt=cfg.DT_PERIOD, dv=cfg.DVEL,
                    lag=args.lag, method=args.method)

    # 2. Map view
    print('\n--- Map view ---')
    coords = {}
    if cfg.STATIONXML and os.path.exists(cfg.STATIONXML):
        try:
            coords = load_station_coords(cfg.STATIONXML)
            print(f'Loaded {len(coords)} station coordinates')
        except Exception as e:
            print(f'Could not read stationxml: {e}')

    if coords:
        # auto-select periods: 4 evenly spaced within the data range
        if args.map_periods:
            map_T = args.map_periods
        else:
            map_T = [0.5, 1.0, 2.0, 3.0, 4.0, 5.0]
            print(f'Map periods: {map_T}')

        plot_map_view(picks, coords, outdir, map_T, comp='ZZ',
                      lag=args.lag, method=args.method,
                      vel_col='group_velocity')
    else:
        print('No station coordinates -- skipping map view')

    # 3. Curves overlaid
    print('\n--- Curves overlaid ---')
    plot_curves_overlaid(picks, outdir, comps=('ZZ', 'TT'),
                         lag=args.lag, method=args.method)

    # 4. Median + percentile envelope
    print('\n--- Median + percentile envelope ---')
    plot_median_envelope(picks, outdir,
                         comps=('ZZ', 'RR', 'TT', 'ZZ-ZR', 'RR-RZ'),
                         lag=args.lag, method=args.method)

    print('\nDone.')


if __name__ == '__main__':
    main()
