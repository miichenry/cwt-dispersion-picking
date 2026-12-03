"""
Diagnostic figure generation for the CWT dispersion picking workflow.

Produces detailed multi-panel figures for each station pair showing:
- CWT/FTAN images per component and lag
- Raw picks from both argmax and topology methods
- QC-filtered picks with rejection reasons
- Far-field boundary (wavelength = distance line)
- Narrowband SNR curve
- Phase-velocity picks (when available)
- Component-product FTAN images
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator
import os


def plot_ftan_diagnostic(
    spair, dist, comp, lag, stack_method,
    amp, per, vel,
    picks_argmax=None,
    picks_topo=None,
    picks_qc=None,
    snr_values=None,
    snr_periods=None,
    phase_picks=None,
    farfield_factor=1.0,
    snr_thresh=5.0,
    output_dir='.',
    extra_info=None,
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
    snr_values : array or None
        Narrowband SNR values per period.
    snr_periods : array or None
        Periods corresponding to snr_values.
    phase_picks : tuple (per, c) or None
        Phase velocity picks.
    farfield_factor : float
        d/lambda threshold for far-field line.
    snr_thresh : float
        SNR threshold for the dashed line.
    output_dir : str
        Output directory.
    extra_info : dict or None
        Additional metadata to display.
    """
    has_phase = phase_picks is not None and len(phase_picks[0]) > 0
    has_snr = snr_values is not None and snr_periods is not None
    n_panels = 2 if has_snr else 1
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

    # Far-field boundary: T where dist / (T * v) = farfield_factor
    # => v = dist / (farfield_factor * T)
    ff_T = np.linspace(per[0], per[-1], 200)
    ff_v = dist / (farfield_factor * ff_T)
    valid = (ff_v >= vel[0]) & (ff_v <= vel[-1])
    if valid.any():
        ax.plot(ff_T[valid], ff_v[valid], 'y--', lw=1.5, alpha=0.8,
                label=f'd/{farfield_factor:.0f}$\\lambda$')

    # Raw picks
    if picks_argmax is not None and len(picks_argmax[0]) > 0:
        ax.plot(picks_argmax[0], picks_argmax[1], 'wx', ms=4, mew=0.8,
                label='argmax (raw)', zorder=3)
    if picks_topo is not None and len(picks_topo[0]) > 0:
        ax.plot(picks_topo[0], picks_topo[1], 'c+', ms=4, mew=0.8,
                label='topology (raw)', zorder=3)

    # QC-filtered picks
    if picks_qc is not None and len(picks_qc[0]) > 0:
        ax.plot(picks_qc[0], picks_qc[1], 'r-', lw=2, alpha=0.9,
                label='QC-passed', zorder=4)
        ax.plot(picks_qc[0], picks_qc[1], 'ro', ms=3, zorder=4)

    display_name = spair.replace('_', ' - ')
    title = f'{display_name}  {comp} ({lag})  d={dist:.3f} km'
    if extra_info:
        for k, v in extra_info.items():
            title += f'\n{k}: {v}'
    ax.set_title(title, fontsize=10, fontweight='bold')
    ax.set_xlabel('Period (s)')
    ax.set_ylabel('Group velocity (km/s)')
    ax.legend(loc='upper right', fontsize=7, framealpha=0.8)
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())

    # ── Panel 2: SNR vs period ──────────────────────────────────────────
    if has_snr:
        ax2 = axes[1]
        snr_db = 20 * np.log10(np.maximum(snr_values, 1e-6))
        ax2.plot(snr_periods, snr_db, 'k-', lw=1)
        ax2.axhline(20 * np.log10(snr_thresh), color='r', ls='--', lw=1,
                     label=f'SNR thresh = {snr_thresh:.0f} ({20*np.log10(snr_thresh):.1f} dB)')
        ax2.fill_between(snr_periods, snr_db,
                         20 * np.log10(snr_thresh),
                         where=snr_db >= 20 * np.log10(snr_thresh),
                         color='green', alpha=0.2, label='passes')
        ax2.fill_between(snr_periods, snr_db,
                         20 * np.log10(snr_thresh),
                         where=snr_db < 20 * np.log10(snr_thresh),
                         color='red', alpha=0.2, label='fails')
        ax2.set_xlabel('Period (s)')
        ax2.set_ylabel('SNR (dB)')
        ax2.set_title('Narrowband SNR', fontsize=10)
        ax2.legend(fontsize=7)
        ax2.xaxis.set_minor_locator(AutoMinorLocator())
        ax2.set_xlim(per[0], per[-1])

    # ── Panel 3: Phase velocity ─────────────────────────────────────────
    if has_phase:
        ax3 = axes[-1]
        pp, pc = phase_picks
        ax3.plot(pp, pc, 'b.-', ms=5, lw=1.5, label='phase velocity')
        # Also plot group velocity for comparison
        if picks_qc is not None and len(picks_qc[0]) > 0:
            ax3.plot(picks_qc[0], picks_qc[1], 'r.-', ms=4, lw=1,
                     alpha=0.6, label='group velocity')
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

        # Far-field line
        ff_T = np.linspace(per[0], per[-1], 200)
        ff_v = dist / ff_T
        valid_ff = (ff_v >= vel[0]) & (ff_v <= vel[-1])
        if valid_ff.any():
            ax.plot(ff_T[valid_ff], ff_v[valid_ff], 'y--', lw=1, alpha=0.7)

        # Raw picks
        if panel.get('picks_argmax') and len(panel['picks_argmax'][0]) > 0:
            ax.plot(panel['picks_argmax'][0], panel['picks_argmax'][1],
                    'wx', ms=3, mew=0.6)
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

    fig.tight_layout()
    fname = f'{spair}_summary.png'
    fig.savefig(os.path.join(output_dir, fname), dpi=150, bbox_inches='tight')
    plt.close(fig)
