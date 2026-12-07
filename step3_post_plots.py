#!/usr/bin/env python3
"""
Post-processing diagnostic plots for the CWT dispersion picking workflow.

Reads the merged tables written by step1_merge_picks.py (OUTPUT_MERGED):
  - CWT_phase_qc_merged.csv : per-pick QC table (single components)
  - CWT_export_merged.csv   : per-pair export medians (kind, kept)
  - CWT_snr*_dlambda*.csv   : raw group picks (only source of products
                              all4, ZZ-ZR, RR-RZ)

Group-velocity figures use QC-passed picks (group_ok == 1, period =
nominal_period) for single components and the raw group table for product
components. With --no_qc (or if the QC table is missing) every component
comes from the raw group table, as in the old step2/step3.

Figures (all in OUTPUT_MERGED, or in --merged_dir):
  1. histograms_density.png          period-group velocity density per component
     histograms_ZZ_by_distance.png   ZZ density per inter-station distance quartile
  2. map_GLR0_group_velocity*.png    raypath maps at fixed periods (needs obspy
                                     + cartopy + STATIONXML; skipped otherwise)
  3. curves_overlaid_<comp>.png      per-pair group curves (QC) and export phase
                                     curves (kept), colored by distance
  4. median_envelope.png             median + 5/95 percentile: group (left) and
                                     phase_ok phase velocity + export kept
                                     medians + reference curve (right)

Usage:
    python step3_post_plots.py --config configs/geonat.yaml [--tmax 3.0]
        [--lag sym] [--method argmax|topology|all] [--score_thresh 0]
        [--no_qc] [--qc_csv F] [--export_csv F] [--merged_dir D] [raw_group.csv]

--merged_dir D reads the QC and export tables from D (e.g. the
mad2-2/ folder written by step5_mad_filter.py) and writes the figures
there; the raw table for the products still comes from OUTPUT_MERGED.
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
from step1_merge_picks import (merged_paths, read_merged,
                               PHASE_QC_MERGED_NAME, EXPORT_MERGED_NAME)
from step4_phase_check import read_phase_ref

try:
    from obspy import read_inventory
    import cartopy.crs as ccrs
    import cartopy.io.img_tiles as cimgt
    HAVE_MAP = True
except ImportError as _e:
    HAVE_MAP = False
    _MAP_IMPORT_ERROR = str(_e)

SINGLE_COMPS = ('ZZ', 'ZR', 'RZ', 'RR', 'TT', 'GLR0')
PRODUCT_COMPS = ('all4', 'ZZ-ZR', 'RR-RZ')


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
    """Standard pick filter for a given component (method='all' keeps both)."""
    sel = picks[picks.component == comp].copy()
    if 'lag' in sel.columns and comp not in ['all4']:
        sel = sel[sel.lag == lag]
    if 'pick_method' in sel.columns and method != 'all':
        sel = sel[sel.pick_method == method]
    if 'score' in sel.columns and score_thresh:
        sel = sel[sel.score >= score_thresh]
    return sel


def _read_optional(path, label, keep=None, drop=()):
    df = read_merged(path, keep=keep, drop=drop)
    if df is None:
        print(f'{label} not found ({path})')
    else:
        print(f'Reading {label}: {path}  ({len(df)} rows kept)')
    return df


def build_group_table(raw, qc, use_qc=True):
    """Unified group-pick table: columns inst_period, group_velocity, ...

    Single components come from the QC table (group_ok == 1, period =
    nominal_period) when available; product components always come from the
    raw group table.
    """
    parts = []
    if raw is not None:
        raw = raw.copy()
        if 'stasrc' not in raw.columns and 'station1' in raw.columns:
            raw['stasrc'], raw['starcv'] = raw.station1, raw.station2
        if use_qc and qc is not None:
            raw = raw[~raw.component.isin(SINGLE_COMPS)]
        raw['source'] = 'raw'
        parts.append(raw)
    if use_qc and qc is not None:
        g = qc[qc.group_ok == 1].copy()
        g['inst_period'] = g['nominal_period']
        g['stasrc'], g['starcv'] = g.station1, g.station2
        g['source'] = 'qc'
        parts.append(g)
    if not parts:
        return pd.DataFrame(columns=['inst_period', 'group_velocity',
                                     'component'])
    return pd.concat(parts, ignore_index=True, sort=False)


def build_phase_table(qc, lag='sym', method='all'):
    """phase_ok picks from the QC table (raw phase velocity, no Hankel)."""
    if qc is None:
        return None
    ph = qc[qc.phase_ok == 1]
    if 'lag' in ph.columns:
        ph = ph[ph.lag == lag]
    if method != 'all':
        ph = ph[ph.pick_method == method]
    return ph


def _per_period_stats(per, vel, min_count):
    """Median / 5th / 95th percentile at each unique period with >= min_count."""
    per = np.round(np.asarray(per, float), 3)
    vel = np.asarray(vel, float)
    T = np.sort(np.unique(per))
    rows = []
    for t in T:
        v = vel[per == t]
        if len(v) >= min_count:
            rows.append((t, np.median(v), np.percentile(v, 5),
                         np.percentile(v, 95)))
    if not rows:
        return None
    return np.array(rows).T


def _nan_gaps(x, y, max_step, step=None):
    """Insert NaN where consecutive ``step`` values (default: x) jump by more
    than max_step (line breaks)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if len(x) < 2:
        return x, y
    step = x if step is None else np.asarray(step, float)
    brk = np.where(np.diff(step) > max_step)[0]
    return np.insert(x, brk + 1, np.nan), np.insert(y, brk + 1, np.nan)


# ============================================================================
# 1. Density histograms
# ============================================================================

def _density_panel(ax, fig, per, gv, bins, dmax=None):
    heatmap, xe, ye = np.histogram2d(per, gv, bins=bins)
    kw = dict(cmap='nipy_spectral')
    if dmax:
        kw.update(vmin=0, vmax=dmax)
    im = ax.pcolormesh(xe, ye, heatmap.T, **kw)
    fig.colorbar(im, ax=ax, shrink=0.6, label='# picks')

    # mean +/- 2 std
    uniq_T = np.unique(per)
    mean_v = np.array([np.mean(gv[per == t]) for t in uniq_T])
    std_v = np.array([np.std(gv[per == t]) for t in uniq_T])
    ax.plot(uniq_T, mean_v, 'w--', lw=1.5)
    ax.plot(uniq_T, mean_v + 2 * std_v, 'w:', lw=1)
    ax.plot(uniq_T, mean_v - 2 * std_v, 'w:', lw=1)
    ax.set(xlim=(xe[0], xe[-1]), ylim=(ye[0], ye[-1]))
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())


def plot_histograms(picks, outdir, tmin, tmax, vmin, vmax, dt, dv,
                    lag='sym', method='argmax', score_thresh=0.0,
                    src_label=''):
    """Period-velocity density histograms per component."""
    comp_list = ['ZZ', 'ZR', 'RZ', 'RR', 'all4', 'ZZ-ZR', 'RR-RZ', 'TT']
    if 'GLR0' in set(picks.component):
        comp_list.append('GLR0')
    # align bin edges to data resolution (centered on data values to avoid gaps)
    bins = [np.arange(tmin - dt / 2, tmax + dt, dt),
            np.arange(vmin - dv / 2, vmax + dv, dv)]

    ncols = 2
    nrows = -(-len(comp_list) // ncols)
    fig, axs = plt.subplots(nrows, ncols, figsize=(12, 3.5 * nrows),
                            squeeze=False)
    for ax in axs.flat[len(comp_list):]:
        ax.set_visible(False)

    for i, comp in enumerate(comp_list):
        row, col = divmod(i, ncols)
        ax = axs[row, col]
        sel = filter_picks(picks, comp, lag=lag, method=method,
                           score_thresh=score_thresh)

        if len(sel) == 0:
            ax.text(0.5, 0.5, f'{comp}\nNo picks', transform=ax.transAxes,
                    ha='center', va='center')
            continue

        _density_panel(ax, fig, sel.inst_period.values,
                       sel.group_velocity.values, bins)
        src = sel.source.iloc[0] if 'source' in sel.columns else ''
        ax.text(0.03, 0.95, f'{comp}  ({src}, n={len(sel)})',
                transform=ax.transAxes, fontsize=10,
                fontweight='bold', va='top', backgroundcolor='w')
        ax.set_xlabel('Period (s)')
        ax.set_ylabel('Group velocity (km/s)')

    sc = f', score>={score_thresh:g}' if score_thresh else ''
    fig.suptitle(f'Pick density  ({method}, lag={lag}{sc}){src_label}',
                 fontsize=13, fontweight='bold')
    fig.tight_layout()
    out = os.path.join(outdir, 'histograms_density.png')
    fig.savefig(out, dpi=200, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved: {out}')

    # Distance-binned ZZ
    zz = filter_picks(picks, 'ZZ', lag=lag, method=method,
                      score_thresh=score_thresh)
    if 'distance' in zz.columns and len(zz) > 0:
        quartiles = zz.distance.quantile([0, 0.25, 0.5, 0.75, 1.0]).values
        fig2, axs2 = plt.subplots(2, 2, figsize=(12, 8))
        for iq in range(4):
            row, col = divmod(iq, 2)
            dlo, dhi = quartiles[iq], quartiles[iq + 1]
            sub = zz[(zz.distance >= dlo) & (zz.distance <= dhi)]
            ax = axs2[row, col]
            if len(sub) > 0:
                _density_panel(ax, fig2, sub.inst_period.values,
                               sub.group_velocity.values, bins)
            ax.set_title(f'd = {dlo:.1f}-{dhi:.1f} km  (n={len(sub)})')
            ax.set_xlabel('Period (s)')
            ax.set_ylabel('Group velocity (km/s)')
        fig2.suptitle(f'ZZ picks by distance quartile  ({method}, lag={lag})'
                      f'{src_label}', fontsize=13, fontweight='bold')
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

def _pair_column(sel):
    if 'pair' in sel.columns:
        return sel
    sel = sel.copy()
    if 'stasrc' in sel.columns and 'starcv' in sel.columns:
        sel['pair'] = sel.stasrc + '_' + sel.starcv
    else:
        sel['pair'] = 'unknown'
    return sel


def _shown(n_drawn, n_total):
    """'N pairs' or 'n of N pairs shown (random)' for overlay titles."""
    if n_drawn < n_total:
        return f'{n_drawn} of {n_total} pairs shown (random)'
    return f'{n_total} pairs'


def _draw_pair_curves(ax, sel, xcol, ycol, cmap, norm, pairs, max_step,
                      step_col=None):
    for p, sub in sel[sel.pair.isin(pairs)].groupby('pair'):
        sub = sub.sort_values(xcol)
        d = sub.distance.iloc[0] if 'distance' in sub.columns else 0
        step = sub[step_col].values if step_col else None
        x, y = _nan_gaps(sub[xcol].values, sub[ycol].values, max_step, step)
        ax.plot(x, y, color=cmap(norm(d)), lw=0.4, alpha=0.5)


def plot_curves_overlaid(picks, outdir, comps=('ZZ', 'TT'),
                         lag='sym', method='argmax', score_thresh=0.0,
                         export=None, max_curves=5000):
    """Per-pair dispersion curves, colored by distance.

    Left: group picks (QC-passed for single components). Right, if the merged
    export table is given: kept phase-velocity export curves (Hankel-corrected
    medians, the inversion input) for the same component and lag.
    """
    rng = np.random.default_rng(0)
    cmap = plt.cm.viridis
    for comp in comps:
        sel = _pair_column(filter_picks(picks, comp, lag=lag, method=method,
                                        score_thresh=score_thresh))
        ph = None
        if export is not None:
            ph = export[(export.kind == 'phase') & (export.kept == 1) &
                        (export.component == comp) & (export.lag == lag)]
        if len(sel) == 0 and (ph is None or len(ph) == 0):
            continue

        dists = pd.concat([sel.distance if 'distance' in sel else pd.Series(dtype=float),
                           ph.distance if ph is not None else pd.Series(dtype=float)])
        if len(dists) and dists.max() > dists.min():
            norm = plt.Normalize(dists.min(), dists.max())
        else:
            norm = plt.Normalize(0, 1)

        ncol = 2 if ph is not None else 1
        # same linear period and velocity axes in both panels
        fig, axs = plt.subplots(1, ncol, figsize=(9.5 * ncol, 6), squeeze=False,
                                sharex=True, sharey=True)
        axs = axs[0]

        pairs = sel.pair.unique()
        n_group = len(pairs)
        if len(pairs) > max_curves:
            pairs = rng.choice(pairs, max_curves, replace=False)
        _draw_pair_curves(axs[0], sel, 'inst_period', 'group_velocity',
                          cmap, norm, pairs, 1.5 * cfg.DT_PERIOD)
        src = sel.source.iloc[0] if ('source' in sel.columns and len(sel)) else 'raw'
        what = 'QC-passed picks' if src == 'qc' else 'raw picks (no QC)'
        axs[0].set_title(f'{comp} group velocity: {what}\n'
                         f'{method}, lag={lag}  --  '
                         f'{_shown(len(pairs), n_group)}', fontsize=11)
        axs[0].set_ylabel('Velocity (km/s)')

        if ph is not None:
            ppairs = ph.pair.unique()
            n_phase = len(ppairs)
            if len(ppairs) > max_curves:
                ppairs = rng.choice(ppairs, max_curves, replace=False)
            # break the line only where a period of the (uneven) export
            # grid is missing for that pair
            grid = np.unique(ph.period.values)
            _draw_pair_curves(
                axs[1], ph.assign(k=np.searchsorted(grid, ph.period.values)),
                'period', 'velocity', cmap, norm, ppairs, 1, step_col='k')
            axs[1].set_title(
                f'{comp} phase velocity: exported curves (inversion input)\n'
                f'QC-passed, Hankel-corrected, lag={lag}  --  '
                f'{_shown(len(ppairs), n_phase)}', fontsize=11)

        for ax in axs:
            ax.set_xlabel('Period (s)')
            ax.yaxis.set_minor_locator(AutoMinorLocator())
            ax.xaxis.set_minor_locator(AutoMinorLocator())
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
        sm.set_array([])
        fig.colorbar(sm, ax=list(axs), label='Distance (km)', shrink=0.9)

        out = os.path.join(outdir, f'curves_overlaid_{comp}.png')
        fig.savefig(out, dpi=200, bbox_inches='tight')
        plt.close(fig)
        print(f'Saved: {out}')


# ============================================================================
# 4. Median + percentile envelope
# ============================================================================

def plot_median_envelope(picks, outdir, comps=('ZZ', 'RR', 'TT', 'ZZ-ZR', 'RR-RZ'),
                         lag='sym', method='argmax', score_thresh=0.0,
                         phase=None, export=None, ref=None, min_count=10):
    """Median curve with 5th/95th percentile shading, all components together.

    Left: group velocity. Right (if phase picks or export given): phase_ok
    phase velocity (raw) median + 5/95 band per component, median of the
    kept export phase rows (Hankel-corrected, circles) and the reference
    curve (black dashed).
    """
    have_phase = phase is not None or export is not None
    ncol = 2 if have_phase else 1
    fig, axs = plt.subplots(1, ncol, figsize=(10 if ncol == 1 else 16, 6),
                            squeeze=False, sharey=True)
    axs = axs[0]
    colors = dict(zip(comps, plt.cm.tab10(np.arange(len(comps)) % 10)))

    ax = axs[0]
    for comp in comps:
        sel = filter_picks(picks, comp, lag=lag, method=method,
                           score_thresh=score_thresh)
        st = _per_period_stats(sel.inst_period, sel.group_velocity, min_count)
        if st is None:
            continue
        T, med, p5, p95 = st
        ax.plot(T, med, color=colors[comp], lw=2, label=comp)
        ax.fill_between(T, p5, p95, color=colors[comp], alpha=0.15)
    ax.set_ylabel('Velocity (km/s)')
    ax.set_title(f'Group: median + 5th/95th pct  ({method}, lag={lag})',
                 fontsize=12)

    if have_phase:
        ax = axs[1]
        for comp in comps:
            if comp not in SINGLE_COMPS:
                continue
            if phase is not None:
                sel = phase[phase.component == comp]
                st = _per_period_stats(sel.period, sel.phase_velocity,
                                       min_count)
                if st is not None:
                    T, med, p5, p95 = st
                    ax.plot(T, med, color=colors[comp], lw=2,
                            label=f'{comp} QC-passed phase picks')
                    ax.fill_between(T, p5, p95, color=colors[comp],
                                    alpha=0.15)
            if export is not None:
                ex = export[(export.kind == 'phase') & (export.kept == 1) &
                            (export.component == comp) &
                            (export.lag == lag)]
                st = _per_period_stats(ex.period, ex.velocity,
                                       max(1, min_count // 2))
                if st is not None:
                    T, med, _, _ = st
                    ax.plot(T, med, 'o', color=colors[comp], ms=4, mfc='none',
                            label=f'{comp} exported curves (median)')
        if ref is not None:
            # keep the data's period range: the reference may span more
            xlim = ax.get_xlim() if ax.has_data() else None
            ax.plot(ref[0], ref[1], 'k--', lw=1.2, label='reference')
            if xlim is not None:
                ax.set_xlim(xlim)
        ax.set_title(f'Phase: median + 5th/95th pct  (lag={lag})',
                     fontsize=12)

    for ax in axs:
        ax.set_xlabel('Period (s)')
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8)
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
                        help='Merged raw group CSV (default: from config)')
    parser.add_argument('--config', default=None,
                        help='Path to YAML config file')
    parser.add_argument('--qc_csv', default=None,
                        help='Merged per-pick QC CSV (default: from config)')
    parser.add_argument('--export_csv', default=None,
                        help='Merged export CSV (default: from config)')
    parser.add_argument('--no_qc', action='store_true',
                        help='Use raw group picks for all components')
    parser.add_argument('--tmax', type=float, default=None,
                        help='Maximum period to plot')
    parser.add_argument('--lag', default='sym')
    parser.add_argument('--method', '--pick_method', dest='method',
                        default='argmax',
                        help="argmax | topology | all (default argmax)")
    parser.add_argument('--score_thresh', type=float, default=0.0,
                        help='Minimum pick score for group plots (default 0)')
    parser.add_argument('--merged_dir', default=None,
                        help='Read the QC/export tables from this folder (relative: '
                             'under output_merged) and write the figures there')
    parser.add_argument('--map_periods', type=float, nargs='+',
                        default=None,
                        help='Periods for map view (default: auto)')
    args = parser.parse_args()

    if args.config:
        cfg.load_yaml(args.config)

    paths = merged_paths()
    # Only the rows the plots use: QC picks that passed group or phase QC;
    # raw picks only for the product components when the QC table is used.
    # Only the rows the plots use: group picks of the chosen --method that
    # passed QC, all phase_ok picks (phase panels use both pickers); raw picks only for the product
    # components when the QC table is used (topology on products alone is
    # ~100M rows on GEONAT).
    def _method(d):
        return (d.pick_method == args.method if args.method != 'all'
                else pd.Series(True, index=d.index))

    if args.merged_dir:   # relative paths are under OUTPUT_MERGED
        args.merged_dir = os.path.join(cfg.OUTPUT_MERGED, args.merged_dir)
        paths['phase_qc'] = os.path.join(args.merged_dir, PHASE_QC_MERGED_NAME)
        paths['export'] = os.path.join(args.merged_dir, EXPORT_MERGED_NAME)
    qc = None if args.no_qc else _read_optional(
        args.qc_csv or paths['phase_qc'], 'QC pick table',
        keep=lambda d: ((d.group_ok == 1) & _method(d)) | (d.phase_ok == 1),
        drop=('group_killer', 'phase_killer'))
    use_qc = qc is not None
    raw = _read_optional(
        args.csv_file or paths['group'], 'raw group picks',
        keep=((lambda d: ~d.component.isin(SINGLE_COMPS) & _method(d))
              if use_qc else _method))
    export = _read_optional(args.export_csv or paths['export'], 'export table')
    if raw is None and qc is None:
        raise SystemExit('No merged group or QC table found -- run step1 first')

    picks = build_group_table(raw, qc, use_qc=use_qc)
    src_label = ('  [single comps: QC group_ok; products: raw]' if use_qc
                 else '  [raw group picks]')
    print(f'Group picks for plotting: {len(picks)}{src_label}')
    phase = build_phase_table(qc, lag=args.lag) if qc is not None else None

    if args.tmax:
        picks = picks[picks.inst_period <= args.tmax]
        if phase is not None:
            phase = phase[phase.period <= args.tmax]
        if export is not None:
            export = export[export.period <= args.tmax]
        print(f'After tmax={args.tmax}: {len(picks)} group picks')
    if len(picks) == 0:
        raise SystemExit('No group picks to plot')

    outdir = args.merged_dir or cfg.OUTPUT_MERGED
    os.makedirs(outdir, exist_ok=True)

    tmin = cfg.TMIN
    tmax = args.tmax or picks.inst_period.max() + 0.1
    vmin = cfg.VG_MIN
    vmax = cfg.VG_MAX

    ref = None
    if cfg.PHASE_REF_FILE and os.path.exists(cfg.PHASE_REF_FILE):
        try:
            ref = read_phase_ref(cfg.PHASE_REF_FILE)
            if args.tmax:
                keep = ref[0] <= args.tmax
                ref = ref[:, keep]
        except Exception as e:
            print(f'Could not read reference curve: {e}')

    # 1. Density histograms
    print('\n--- Density histograms ---')
    plot_histograms(picks, outdir, tmin, tmax, vmin, vmax,
                    dt=cfg.DT_PERIOD, dv=cfg.DVEL,
                    lag=args.lag, method=args.method,
                    score_thresh=args.score_thresh, src_label=src_label)

    # 2. Map view
    print('\n--- Map view ---')
    coords = {}
    if not HAVE_MAP:
        print(f'obspy/cartopy not available ({_MAP_IMPORT_ERROR}) '
              '-- skipping map view')
    elif cfg.STATIONXML and os.path.exists(cfg.STATIONXML):
        try:
            coords = load_station_coords(cfg.STATIONXML)
            print(f'Loaded {len(coords)} station coordinates')
        except Exception as e:
            print(f'Could not read stationxml: {e}')

    if coords:
        if args.map_periods:
            map_T = args.map_periods
        else:
            map_T = [0.5, 1.0, 2.0, 3.0, 4.0, 5.0]
            print(f'Map periods: {map_T}')

        map_comp = 'GLR0' if 'GLR0' in set(picks.component) else 'ZZ'
        plot_map_view(picks, coords, outdir, map_T, comp=map_comp,
                      lag=args.lag, method=args.method,
                      vel_col='group_velocity')
    elif HAVE_MAP:
        print('No station coordinates -- skipping map view')

    # 3. Curves overlaid
    print('\n--- Curves overlaid ---')
    has_glr0 = 'GLR0' in set(picks.component)
    plot_curves_overlaid(picks, outdir,
                         comps=('ZZ', 'TT') + (('GLR0',) if has_glr0 else ()),
                         lag=args.lag, method=args.method,
                         score_thresh=args.score_thresh, export=export)

    # 4. Median + percentile envelope
    print('\n--- Median + percentile envelope ---')
    plot_median_envelope(picks, outdir,
                         comps=('ZZ', 'RR', 'TT', 'ZZ-ZR', 'RR-RZ')
                         + (('GLR0',) if has_glr0 else ()),
                         lag=args.lag, method=args.method,
                         score_thresh=args.score_thresh,
                         phase=phase, export=export, ref=ref)

    print('\nDone.')


if __name__ == '__main__':
    main()
