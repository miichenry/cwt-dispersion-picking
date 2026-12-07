"""
Diagnostic figure generation for the CWT dispersion picking workflow.

Produces detailed multi-panel figures for each station pair showing:
- CWT/FTAN images per component and lag
- Raw picks from both argmax and topology methods
- QC-filtered picks with rejection reasons
- Far-field boundary (wavelength = distance line)

- Phase-velocity picks (when available)
- Component-product FTAN images
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
import os


def _draw_coi(ax, coi, per, vel):
    """Shade the cone of influence: periods T > COI(U) at each velocity."""
    if coi is None:
        return
    coi = np.clip(np.asarray(coi, float), per[0], per[-1])
    ax.fill_betweenx(vel, coi, per[-1], where=coi < per[-1], color='w',
                     alpha=0.25, hatch='//', edgecolor='w', lw=0, zorder=2)
    ax.plot(coi, vel, 'w:', lw=1.2, label='COI', zorder=2)


def _farfield_curves(ax, dist, per, vel, farfield, farfield_T, lw=1.5):
    """Group far-field limits on an FTAN panel (period x group velocity).

    Per-pick mode (farfield_T None): curves U = dist / (ff * T) for
    ff = farfield[0] (near field above it) and farfield[1] (too far below).
    Per-pair mode: vertical lines at Tmin_pair / Tmax_pair.
    """
    if farfield_T is not None:
        for t in farfield_T:
            if per[0] <= t <= per[-1]:
                ax.axvline(t, color='y', ls='--', lw=lw, alpha=0.8)
        return
    T = np.linspace(per[0], per[-1], 400)
    for ff, ls in zip(farfield, ('--', '-.')):
        if not ff:
            continue
        v = dist / (ff * T)
        ok = (v >= vel[0]) & (v <= vel[-1])
        if ok.any():
            ax.plot(T[ok], v[ok], color='y', ls=ls, lw=lw, alpha=0.85)


def _farfield_handles(farfield, farfield_T):
    """Legend entries matching _farfield_curves."""
    from matplotlib.lines import Line2D
    if farfield_T is not None:
        return [Line2D([], [], color='y', ls='--', lw=1.5,
                       label='far-field $T_{min}$/$T_{max}$ pair')]
    h = [Line2D([], [], color='y', ls='--', lw=1.5,
                label=f'd = {farfield[0]:g}$\\lambda$ (U above: too close)')]
    if len(farfield) > 1 and farfield[1]:
        h.append(Line2D([], [], color='y', ls='-.', lw=1.5,
                        label=f'd = {farfield[1]:g}$\\lambda$ (U below: too far)'))
    return h


def plot_ftan_diagnostic(
    spair, dist, comp, lag, stack_method,
    amp, per, vel,
    picks_argmax=None,
    picks_topo=None,
    picks_qc=None,
    phase_picks=None,
    farfield=(3.0, 10.0),
    farfield_T=None,
    phase_ff_min=None,
    output_dir='.',
    extra_info=None,
    coi=None,
):
    """
    Single-component FTAN diagnostic figure with QC detail.

    Parameters
    ----------
    spair : str
        Station pair name.
    dist : float
        Inter-station distance (km).
    comp : str
        Component name (e.g. 'ZZ').
    lag : str
        Lag type ('pos', 'neg', 'sym').
    stack_method : str
        Stack method name.
    amp : 2-D array (n_period, n_vel)
        FTAN image.
    per, vel : 1-D arrays
        Period and velocity axes.
    picks_argmax : tuple (per, gv) or None
        Raw argmax picks.
    picks_topo : tuple (per, gv, score) or None
        Raw topology picks.
    picks_qc : tuple (per, gv) or None
        QC-filtered picks.
    phase_picks : tuple (per, c) or None
        Phase velocity picks.
    farfield : tuple (min_wl, max_wl)
        Group far-field limits: curves U = dist / (ff * T).
    farfield_T : tuple (Tmin_pair, Tmax_pair) or None
        Per-pair far-field period window: drawn as vertical lines instead
        of the per-pick curves.
    phase_ff_min : float or None
        Phase far-field limit of the export: curve c = dist / (ff * T) on
        the phase panel.
    output_dir : str
        Output directory.
    extra_info : dict or None
        Additional metadata to display.
    """
    has_phase = phase_picks is not None and len(phase_picks[0]) > 0
    n_panels = 1
    if has_phase:
        n_panels += 1

    fig, axes = plt.subplots(1, n_panels, figsize=(5 * n_panels + 1, 5))
    if n_panels == 1:
        axes = [axes]

    # ── Panel 1: FTAN image with picks ──────────────────────────────────
    ax = axes[0]
    im = ax.imshow(
        amp.T, aspect='auto', origin='lower',
        extent=[per[0], per[-1], vel[0], vel[-1]],
        cmap='inferno', interpolation='bilinear')
    fig.colorbar(im, ax=ax, shrink=0.7, label='Norm. amplitude')
    _draw_coi(ax, coi, per, vel)

    _farfield_curves(ax, dist, per, vel, farfield, farfield_T)

    # Raw picks
    if picks_argmax is not None and len(picks_argmax[0]) > 0:
        ax.plot(picks_argmax[0], picks_argmax[1], 'x', color='#0080ff', ms=4, mew=0.8,
                label='argmax (raw)', zorder=3)
    if picks_topo is not None and len(picks_topo[0]) > 0:
        ax.plot(picks_topo[0], picks_topo[1], 'c+', ms=4, mew=0.8,
                label='topology (raw)', zorder=3)

    # QC-filtered picks
    if picks_qc is not None and len(picks_qc[0]) > 0:
        ax.plot(picks_qc[0], picks_qc[1], 'r-', lw=2, alpha=0.9,
                label='group QC-passed', zorder=4)
        ax.plot(picks_qc[0], picks_qc[1], 'ro', ms=3, zorder=4)

    display_name = spair.replace('_', ' - ')
    title = f'{display_name}  {comp} ({lag})  d={dist:.3f} km'
    if extra_info:
        for k, v in extra_info.items():
            title += f'\n{k}: {v}'
    ax.set_title(title, fontsize=10, fontweight='bold')
    ax.set_xlabel('Period (s)')
    ax.set_ylabel('Group velocity (km/s)')
    handles = (ax.get_legend_handles_labels()[0]
               + _farfield_handles(farfield, farfield_T))
    ax.legend(handles=handles, loc='upper right', fontsize=7,
              framealpha=0.8)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())

    # ── Panel 2: Phase velocity ─────────────────────────────────────────
    if has_phase:
        ax3 = axes[-1]
        pp, pc = phase_picks
        ax3.plot(pp, pc, 'b.-', ms=5, lw=1.5,
                 label='phase velocity (QC-passed)')
        # Also plot group velocity for comparison
        if picks_qc is not None and len(picks_qc[0]) > 0:
            ax3.plot(picks_qc[0], picks_qc[1], 'r.-', ms=4, lw=1,
                     alpha=0.6, label='group velocity (QC-passed)')
        if phase_ff_min:
            # export drops c > dist / (phase_ff_min * T)
            lo, hi = ax3.get_ylim()
            T = np.linspace(per[0], per[-1], 400)
            cl = dist / (phase_ff_min * T)
            ok = (cl >= lo) & (cl <= hi)
            if ok.any():
                ax3.plot(T[ok], cl[ok], color='0.4', ls='--', lw=1,
                         label=f'd = {phase_ff_min:g}$\\lambda_c$ '
                               '(c above: dropped at export)')
            ax3.set_ylim(lo, hi)
        ax3.set_xlabel('Period (s)')
        ax3.set_ylabel('Velocity (km/s)')
        ax3.set_title('Phase & group velocity', fontsize=10)
        ax3.legend(fontsize=7)
        ax3.xaxis.set_minor_locator(AutoMinorLocator())
        ax3.set_xlim(per[0], per[-1])

    fig.tight_layout()
    fname = f'{spair}_{comp}_{stack_method}_{lag}.png'
    fig.savefig(os.path.join(output_dir, fname), dpi=150, bbox_inches='tight')
    plt.close(fig)


def plot_pair_summary(
    spair, dist, stack_method,
    ftan_data,
    output_dir='.',
    farfield=(3.0, 10.0),
    farfield_T=None,
):
    """
    Multi-panel summary figure for one station pair across all components.

    Parameters
    ----------
    spair : str
        Station pair name.
    dist : float
        Inter-station distance (km).
    stack_method : str
        Stack method.
    ftan_data : list of dict
        One dict per panel with keys:
        - comp, lag: str
        - amp, per, vel: arrays
        - picks_argmax: (per, gv) or None
        - picks_topo: (per, gv, score) or None
        - picks_qc: (per, gv) or None
        - phase_picks: (per, c) or None
    output_dir : str
        Output directory.
    """
    n = len(ftan_data)
    if n == 0:
        return

    ncols = min(n, 4)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.5 * ncols, 4 * nrows),
                             squeeze=False)

    display_name = spair.replace('_', ' - ')
    fig.suptitle(f'{display_name}   dist = {dist:.3f} km   ({stack_method})',
                 fontsize=13, fontweight='bold', y=1.02)

    for i, panel in enumerate(ftan_data):
        row, col = divmod(i, ncols)
        ax = axes[row, col]

        amp = panel['amp']
        per = panel['per']
        vel = panel['vel']

        ax.imshow(amp.T, aspect='auto', origin='lower',
                  extent=[per[0], per[-1], vel[0], vel[-1]],
                  cmap='inferno', interpolation='bilinear')

        _draw_coi(ax, panel.get('coi'), per, vel)

        _farfield_curves(ax, dist, per, vel, farfield, farfield_T, lw=1)

        # Raw picks
        if panel.get('picks_argmax') and len(panel['picks_argmax'][0]) > 0:
            ax.plot(panel['picks_argmax'][0], panel['picks_argmax'][1],
                    'x', color='#0080ff', ms=3, mew=0.6)
        if panel.get('picks_topo') and len(panel['picks_topo'][0]) > 0:
            ax.plot(panel['picks_topo'][0], panel['picks_topo'][1],
                    'c+', ms=3, mew=0.6)

        # QC picks
        if panel.get('picks_qc') and len(panel['picks_qc'][0]) > 0:
            ax.plot(panel['picks_qc'][0], panel['picks_qc'][1],
                    'r-o', ms=2, lw=1.5)

        # Phase picks
        if panel.get('phase_picks') and len(panel['phase_picks'][0]) > 0:
            ax.plot(panel['phase_picks'][0], panel['phase_picks'][1],
                    'b-s', ms=2, lw=1)

        label = f"{panel['comp']} ({panel['lag']})"
        ax.text(0.03, 0.95, label, transform=ax.transAxes, fontsize=9,
                fontweight='bold', va='top', color='white',
                bbox=dict(boxstyle='round,pad=0.2', fc='black', alpha=0.6))
        ax.set_xlabel('Period (s)', fontsize=8)
        ax.set_ylabel('Vg (km/s)', fontsize=8)
        ax.tick_params(labelsize=7)

    # Hide empty axes
    for i in range(n, nrows * ncols):
        row, col = divmod(i, ncols)
        axes[row, col].set_visible(False)

    # One legend for all panels (proxy artists, dark frame so the blue
    # argmax, cyan topology and white COI entries stay visible)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [
        Line2D([], [], color='#0080ff', marker='x', ls='', ms=5, mew=0.8,
               label='argmax (raw)'),
        Line2D([], [], color='c', marker='+', ls='', ms=6, mew=0.8,
               label='topology (raw)'),
        Line2D([], [], color='r', marker='o', ms=3, lw=1.5,
               label='group QC-passed'),
        Line2D([], [], color='b', marker='s', ms=3, lw=1,
               label='phase QC-passed'),
        *_farfield_handles(farfield, farfield_T),
        Patch(facecolor=(1, 1, 1, 0.25), edgecolor='w', hatch='//',
              label='COI', ls=':'),
    ]
    fig.tight_layout()
    fig.legend(handles=handles, loc='upper center', ncol=len(handles),
               bbox_to_anchor=(0.5, 0.0), fontsize=9, facecolor='0.3',
               edgecolor='0.3', labelcolor='w', framealpha=1)
    fname = f'{spair}_summary.png'
    fig.savefig(os.path.join(output_dir, fname), dpi=150, bbox_inches='tight')
    plt.close(fig)
