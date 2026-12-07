#!/usr/bin/env python3
"""
Main per-pair processing script for CWT-based dispersion picking.

Usage:
    python pick_dispersion.py [--config configs/geonat.yaml] <h5_file>

Reads a NoisePy stacked cross-correlation H5 file and:
1. Computes CWT/FTAN images for all components and lag types
2. Picks group velocity (argmax + topology) with COI filtering
3. Computes geometric-mean component products (group picks only, no phase)
4. Measures phase velocity (Bensen et al. 2007) for argmax + topology picks,
   on the PHASE_STACK_TYPE trace (default linear stack) at the group picks
5. Runs the full QC pipeline (SNR, farfield, band-edge, c>U, dedupe, ridge)
   G_LR0 ('GLR0' in COMPONENTS) is a derived component built from ZZ, RR,
   ZR, RZ of each stack (STACK_TYPE for group, PHASE_STACK_TYPE for phase)
   and processed like any other one.
   Phase velocity only on PHASE_COMPONENTS (default GLR0, as Haute-Sorne).
6. Writes raw group picks, the per-pick QC table (disp_phase/) and the
   exported curves, one value per CWT period (export/)
7. Generates detailed diagnostic FTAN figures
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')

import config as cfg
import cwt_dispersion as cwt
from phase_velocity import compute_cwt, phase_for_picks
from quality_control import (quality_control, export_curves, load_bounds,
                             farfield_period_limits)
from plotting import plot_ftan_diagnostic, plot_pair_summary


def read_h5(sfile, stack_types, components):
    """Read cross-correlation traces for one or more stacks from an H5 file.

    stack_types : list of AuxiliaryData keys, e.g. [cfg.STACK_TYPE,
        cfg.PHASE_STACK_TYPE]; duplicates are read once. Metadata comes from
        the ZZ trace of the first one (the group stack), which must exist.
    Returns (meta, data) with data[stack_type][component] = 1-D trace.
    A stack or component absent from the file is simply missing from the
    dict (an absent stack maps to {}).
    """
    import pyasdf
    data = {}
    with pyasdf.ASDFDataSet(sfile, mode='r') as ds:
        ref = ds.auxiliary_data[stack_types[0]]['ZZ']
        meta = {
            'maxlag': ref.parameters['maxlag'],
            'dist': ref.parameters['dist'],
            'dt': ref.parameters['dt'],
            'azi': ref.parameters['azi'],
            'baz': ref.parameters['baz'],
        }
        for stack in dict.fromkeys(stack_types):
            data[stack] = {}
            for comp in components:
                try:
                    data[stack][comp] = ds.auxiliary_data[stack][comp].data[:]
                except Exception:
                    pass
    return meta, data


def split_lags(tdata, dt, maxlag):
    """Split full CCF into positive, negative, and symmetric lags."""
    npts = len(tdata)
    mid = npts // 2
    neg = tdata[:mid + 1][::-1]
    pos = tdata[mid:]
    sym = 0.5 * (pos + np.flip(tdata[:mid + 1], axis=0))
    return {'neg': neg, 'pos': pos, 'sym': sym}


GLR0_INPUTS = ('ZZ', 'RR', 'ZR', 'RZ')


def build_glr0(zz, rr, zr, rz, nu=2.0):
    """Rayleigh fundamental-mode trace G_LR0 (Nayak & Thurber 2020).

    Inputs are full two-sided traces (t = 0 at index len // 2, as in
    split_lags) of one stack, in NoisePy naming: first letter = source
    (virtual source) station, second = receiver; R points from source to
    receiver at both stations. For a retrograde Rayleigh wave travelling
    source -> receiver (positive lag), ZR = -e*H[ZZ], RZ = +e*H[ZZ] and
    RR = +e^2*ZZ (H = Hilbert transform, e = H/V ratio). On the negative
    lag the wave travels the other way and, the trace being time-reversed
    there, both Hilbert signs flip. So ZR is aligned with ZZ by
    +sign(t)*H[ZR], RZ by -sign(t)*H[RZ]; this was checked on GEONAT
    linear stacks (0.3-1 Hz, 40 pairs: median correlation with ZZ over
    dist/4..dist/1 s of +0.31/+0.41 on pos and +0.39/+0.47 on neg lag).

    Returns the phase-weighted stack of ZZ, RR and the shifted ZR, RZ:
    mean(traces) * |mean(exp(i*phi_k))|**nu (Schimmel & Paulssen 1997),
    phi_k the instantaneous phase of each aligned trace. Amplitudes are not
    normalised, so their relative sizes are kept.
    """
    from scipy.signal import hilbert
    x = [np.asarray(a, dtype=float) for a in (zz, rr, zr, rz)]
    n = len(x[0])
    if any(len(a) != n for a in x):
        raise ValueError('G_LR0 inputs differ in length')
    sgn = np.sign(np.arange(n) - n // 2)
    tr = np.array([x[0], x[1],
                   sgn * np.imag(hilbert(x[2])),
                   -sgn * np.imag(hilbert(x[3]))])
    coh = np.abs(np.mean(np.exp(1j * np.angle(hilbert(tr, axis=1))),
                         axis=0)) ** nu
    return tr.mean(axis=0) * coh


def add_glr0(stacks):
    """Add 'GLR0' to each stack dict, built from that stack's own traces.

    Group picks and SNR then use the STACK_TYPE (PWS) G_LR0 and phase the
    PHASE_STACK_TYPE (linear) G_LR0, as for every other component. A stack
    missing an input gets no GLR0 (warning).
    """
    for name, data in stacks.items():
        miss = [c for c in GLR0_INPUTS if c not in data]
        if miss:
            print(f'  WARNING: GLR0 skipped for {name}, '
                  f'{",".join(miss)} missing')
            continue
        data['GLR0'] = build_glr0(*(data[c] for c in GLR0_INPUTS),
                                  nu=cfg.GLR0_PWS_POWER)


def pair_farfield_T(dist, c_ref):
    """(Tmin_pair, Tmax_pair) when QC_FARFIELD_PER_PAIR is on, else None
    (per-pick far-field test). Falls back to per-pick without a reference."""
    if not cfg.QC_FARFIELD_PER_PAIR:
        return None
    if c_ref is None or not hasattr(c_ref, 'x'):
        print('  WARNING: qc_farfield_per_pair needs phase_ref_file; '
              'using the per-pick far-field test')
        return None
    ff = farfield_period_limits(dist, c_ref.x, c_ref.y, cfg.QC_FARFIELD)
    if not np.all(np.isfinite(ff)):
        print('  WARNING: no far-field period window from the reference; '
              'using the per-pick far-field test')
        return None
    print(f'  Far-field periods (d/lambda in {cfg.QC_FARFIELD}): '
          f'Tmin_pair={ff[0]:.3f} s, Tmax_pair={ff[1]:.3f} s')
    return ff


def _read_ref(path):
    """c(T) interpolator from a CSV (period,phase_velocity) or a two-column
    text file (period, c) as used by Haute-Sorne; NaN outside its band."""
    from scipy.interpolate import interp1d
    try:
        df = pd.read_csv(path)
        T, c = df['period'].values, df['phase_velocity'].values
    except (KeyError, ValueError, pd.errors.ParserError):
        a = np.loadtxt(path)
        T, c = a[:, 0], a[:, 1]
    o = np.argsort(T)
    return interp1d(T[o], c[o], bounds_error=False, fill_value=np.nan)


def load_reference():
    """Load phase-velocity reference curve(s) from config."""
    if not cfg.DO_PHASE:
        return None
    if not (cfg.PHASE_REF_FILE and os.path.exists(cfg.PHASE_REF_FILE)):
        print('  WARNING: no phase_ref_file -- phase velocities will be NaN '
              '(cycle ambiguity needs a model reference c(T))')
        return None
    c_ref = _read_ref(cfg.PHASE_REF_FILE)
    if cfg.PHASE_REF_FALLBACK and os.path.exists(cfg.PHASE_REF_FALLBACK):
        c_ref.fallback = _read_ref(cfg.PHASE_REF_FALLBACK)
    return c_ref


_fig_count = 0  # figures already in OUTPUT_FIGS, set per pair (see below)


def _count_figs():
    """Number of PNGs in OUTPUT_FIGS.

    run_picking.slurm starts one process per pair, so an in-memory counter
    would reset every pair; counting the folder makes MAX_FIGS a cap for
    the whole run (all array tasks, earlier runs into the same folder
    included). Tasks finishing at the same moment can overshoot it by a few
    figures.
    """
    try:
        return sum(1 for e in os.scandir(cfg.OUTPUT_FIGS)
                   if e.name.endswith('.png'))
    except FileNotFoundError:
        return 0


def process_pair(sfile):
    """Process one H5 file: FTAN, pick, phase, QC, export, plot."""
    global _fig_count

    # Parse station pair name
    fname = os.path.basename(sfile)
    tmp = fname.split('_')
    spair = tmp[0] + '_' + tmp[1].replace('.h5', '')

    # Create output directories
    for d in [cfg.OUTPUT_DISP, cfg.OUTPUT_FIGS, cfg.OUTPUT_MERGED]:
        os.makedirs(d, exist_ok=True)
    if cfg.DO_PHASE:
        os.makedirs(cfg.OUTPUT_PHASE, exist_ok=True)
    if cfg.MAX_FIGS > 0:
        _fig_count = _count_figs()

    # Read data
    # Group picking (FTAN, picks, SNR) uses STACK_TYPE; phase velocity is
    # measured on the PHASE_STACK_TYPE trace at those group picks.
    want_glr0 = 'GLR0' in cfg.COMPONENTS
    read_comps = [c for c in cfg.COMPONENTS if c != 'GLR0']
    if want_glr0:
        read_comps += [c for c in GLR0_INPUTS if c not in read_comps]
    meta, stacks = read_h5(sfile, [cfg.STACK_TYPE, cfg.PHASE_STACK_TYPE],
                           read_comps)
    raw_data = stacks.get(cfg.STACK_TYPE, {})
    phase_data = stacks.get(cfg.PHASE_STACK_TYPE, {})
    if want_glr0:
        add_glr0(stacks)
    dist = meta['dist']
    dt = meta['dt']
    maxlag = meta['maxlag']
    azi = meta['azi']
    baz = meta['baz']

    print(f'Processing {spair}  dist={dist:.3f} km')

    # Open CSV for group-velocity picks (raw)
    dcfile = os.path.join(cfg.OUTPUT_DISP, spair + '_group_all.csv')
    fout = open(dcfile, 'w')
    fout.write('inst_period,group_velocity,score,snr_nbG,snr_bb,'
               'ratio_d_lambda,azimuth,backazimuth,distance,'
               'lag,component,stack_method,pick_method\n')

    # Per-pick QC table (every pick, raw phase + QC verdict) and export
    fphase = fexport = None
    if cfg.DO_PHASE:
        os.makedirs(cfg.OUTPUT_EXPORT, exist_ok=True)
        phase_file = os.path.join(cfg.OUTPUT_PHASE, spair + '_phase.csv')
        fphase = open(phase_file, 'w')
        fphase.write(PHASE_HEADER)
        export_file = os.path.join(cfg.OUTPUT_EXPORT, spair + '_export.csv')
        fexport = open(export_file, 'w')
        fexport.write(EXPORT_HEADER)

    c_ref = load_reference()
    if cfg.DO_PHASE and not set(cfg.PHASE_COMPONENTS) & set(cfg.COMPONENTS):
        print(f'  WARNING: no phase_components {cfg.PHASE_COMPONENTS} in '
              f'components -- no phase velocities')
    ff_T = pair_farfield_T(dist, c_ref)
    phase_bounds = load_bounds(cfg.PHASE_BOUNDS_FILE)
    group_bounds = load_bounds(cfg.GROUP_BOUNDS_FILE)

    # Storage for FTAN images and picks
    CCFdata = {'ccf': {}, 'FTAN': {}, 'coi': {}}
    for lag in ['neg', 'pos', 'sym']:
        CCFdata['ccf'][lag] = {}
        CCFdata['FTAN'][lag] = {}
        CCFdata['coi'][lag] = {}

    summary_panels = []
    grid = None  # (per, vel) of the FTAN images, set by the first success
    stack_label = cfg.STACK_TYPE
    if cfg.DO_PHASE and cfg.PHASE_STACK_TYPE != cfg.STACK_TYPE:
        stack_label = f'{cfg.STACK_TYPE} (group), {cfg.PHASE_STACK_TYPE} (phase)'

    # ── Process each component ──────────────────────────────────────────
    for comp in cfg.COMPONENTS:
        if comp not in raw_data:
            print(f'  Skipping {comp} (not in H5)')
            continue

        gstack = cfg.STACK_TYPE

        lags = split_lags(raw_data[comp], dt, maxlag)
        for lag_name, ccf_lag in lags.items():
            CCFdata['ccf'][lag_name][comp] = ccf_lag

        phase_lags = None
        if cfg.DO_PHASE:
            if comp in phase_data:
                phase_lags = split_lags(phase_data[comp], dt, maxlag)
            else:
                print(f'  WARNING: {comp} not in {cfg.PHASE_STACK_TYPE}; '
                      f'skipping phase velocity/QC for {comp}')

        for lag in cfg.LAG_TYPES:
            ccf_lag = CCFdata['ccf'][lag][comp]

            # Compute FTAN image (with COI)
            try:
                amp, per, vel, coi = cwt.get_disp_image(
                    ccf_lag, dist, dt,
                    Tmin=cfg.TMIN, dT=cfg.DT_PERIOD,
                    vmin=cfg.VG_MIN, vmax=cfg.VG_MAX, dvel=cfg.DVEL,
                    vave=cfg.VAVE)
            except ValueError as e:
                print(f'  FTAN failed for {comp}/{lag}: {e}')
                continue

            CCFdata['FTAN'][lag][comp] = amp
            CCFdata['coi'][lag][comp] = coi
            grid = (per, vel)

            # Pick with both methods
            picks_by_method = {}
            picks_full = {}  # method -> (per, gv, score, snr) for phase/QC
            for pick_method in cfg.PICK_METHODS:
                if pick_method == 'argmax':
                    nper, gv, score = cwt.extract_dispersion(
                        amp, per, vel, dist,
                        vmax=cfg.VG_MAX, maxgap=cfg.MAXGAP,
                        minlambda=cfg.MINLAMBDA, min_seg=cfg.MIN_SEG)
                elif pick_method == 'topology':
                    nper, gv, score = cwt.extract_curves_topology(
                        amp, per, vel, limit=cfg.TOPOLOGY_LIMIT)
                else:
                    continue

                nper = np.atleast_1d(nper)
                gv = np.atleast_1d(gv)
                score = np.atleast_1d(score)

                if len(nper) == 0:
                    picks_by_method[pick_method] = (np.array([]), np.array([]))
                    continue

                # COI filtering
                nper, gv, score = cwt.remove_coi(
                    nper, gv, score, vel, coi)

                if len(nper) == 0:
                    picks_by_method[pick_method] = (np.array([]), np.array([]))
                    continue

                # SNR
                snr_nb, snr_bb = cwt.nb_filt_gauss(
                    ccf_lag, dt, 1.0 / nper, dist, alpha=cfg.SNR_ALPHA,
                    vmin=cfg.VG_MIN, vmax=cfg.VG_MAX,
                    snr_gap_periods=cfg.SNR_GAP_PERIODS,
                    snr_min_noise_s=cfg.SNR_MIN_NOISE_S)

                picks_by_method[pick_method] = (nper.copy(), gv.copy())
                picks_full[pick_method] = (nper, gv, score, snr_nb)

                # Write raw group picks to CSV
                for iii in range(len(nper)):
                    if nper[iii] == 0:
                        continue
                    slambda = nper[iii] * gv[iii]
                    ratio = dist / slambda if slambda > 0 else 0
                    line = (f'{nper[iii]:.5f},{gv[iii]:.5f},{score[iii]:.5f},'
                            f'{snr_nb[iii]:.5f},{snr_bb:.5f},{ratio:.5f},'
                            f'{azi:.2f},{baz:.2f},{dist:.3f},'
                            f'{lag},{comp},{gstack},{pick_method}\n')
                    fout.write(line)

            # Phase velocity + QC on all pickers together (the scale-dedupe
            # gate ranks argmax over topology on the same CWT row)
            qc_table = None
            if phase_lags is not None and picks_full:
                # phase only on PHASE_COMPONENTS; the others still get the
                # CWT period/scale (group QC + export) with NaN phase
                qc_table = _phase_qc(
                    phase_lags[lag], dist, dt, picks_full,
                    c_ref if comp in cfg.PHASE_COMPONENTS else None, ff_T)
                if qc_table is not None:
                    _write_phase_rows(fphase, qc_table, dist, azi, baz,
                                      lag, comp)
                    _write_export_rows(fexport, qc_table, dist, lag, comp,
                                       phase_bounds, group_bounds, gstack,
                                       ff_T)
            picks_qc = None
            if qc_table is not None:
                okq = ((qc_table['pick_method'] == 'argmax') &
                       qc_table['group_ok'])
                picks_qc = (qc_table['nominal_period'][okq],
                            qc_table['group_velocity'][okq])

            phase_plot = None
            if qc_table is not None and qc_table['phase_ok'].any():
                okp = np.where(qc_table['phase_ok'])[0]
                okp = okp[np.argsort(qc_table['T_scale'][okp])]
                phase_plot = (qc_table['T_scale'][okp],
                              qc_table['phase_velocity'][okp])

            # ── Diagnostic figure ───────────────────────────────────────
            plot_comps = getattr(cfg, 'PLOT_COMPONENTS', None)
            plot_lags = getattr(cfg, 'PLOT_LAGS', None)
            want_plot = cfg.PLOT_FTAN
            if want_plot and plot_comps and comp not in plot_comps:
                want_plot = False
            if want_plot and plot_lags and lag not in plot_lags:
                want_plot = False
            if want_plot and cfg.MAX_FIGS > 0 and _fig_count >= cfg.MAX_FIGS:
                want_plot = False
            if want_plot:
                plot_ftan_diagnostic(
                    spair, dist, comp, lag, gstack,
                    amp, per, vel,
                    picks_argmax=picks_by_method.get('argmax'),
                    picks_topo=picks_by_method.get('topology'),
                    picks_qc=picks_qc,
                    phase_picks=phase_plot,
                    farfield=cfg.QC_FARFIELD,
                    farfield_T=ff_T,
                    phase_ff_min=cfg.EXPORT_PHASE_FF_MIN,
                    output_dir=cfg.OUTPUT_FIGS,
                    coi=coi,
                    extra_info={
                        'stack': stack_label,
                        'Tmin': cfg.TMIN,
                        'n_argmax': len(picks_by_method.get('argmax', ([], []))[0]),
                        'n_topo': len(picks_by_method.get('topology', ([], []))[0])},
                )
                _fig_count += 1

            if lag == 'sym' and (not plot_comps or comp in plot_comps):
                summary_panels.append({
                    'comp': comp, 'lag': lag,
                    'amp': amp, 'per': per, 'vel': vel, 'coi': coi,
                    'picks_argmax': picks_by_method.get('argmax'),
                    'picks_topo': picks_by_method.get('topology'),
                    'picks_qc': picks_qc,
                    'phase_picks': phase_plot,
                })

        print(f'  Done: {comp}')

    # ── Component products ──────────────────────────────────────────────
    if cfg.DO_PRODUCTS and grid is not None:
        _write_products(CCFdata, grid, dist, dt, azi, baz,
                        fout, summary_panels, fexport=fexport,
                        group_bounds=group_bounds, ff_T=ff_T)

    fout.close()
    print(f'Wrote group picks: {dcfile}')

    if cfg.DO_PHASE and fphase is not None:
        fphase.close()
        fexport.close()
        print(f'Wrote phase/QC table: {phase_file}')
        print(f'Wrote export curves: {export_file}')

    # Summary figure: one per pair, panels = plot_components (sym lag);
    # counts toward MAX_FIGS like the per-component figures
    if (getattr(cfg, 'PLOT_SUMMARY', False) and summary_panels and
            not (cfg.MAX_FIGS > 0 and _fig_count >= cfg.MAX_FIGS)):
        _fig_count += 1
        plot_pair_summary(spair, dist, stack_label,
                          summary_panels, output_dir=cfg.OUTPUT_FIGS,
                          farfield=cfg.QC_FARFIELD, farfield_T=ff_T)


PHASE_HEADER = ('period,phase_velocity,T_centroid,T_inst,T_scale,'
                'group_velocity,N_ambiguity,snr_nbG,ratio_d_lambda,'
                'azimuth,backazimuth,distance,'
                'lag,component,stack_method,pick_method,'
                'nominal_period,score,group_ok,phase_ok,'
                'group_killer,phase_killer\n')
EXPORT_HEADER = ('kind,period,velocity,std,count,dropped_by,in_arm_band,'
                 'kept,distance,lag,component,stack_method,'
                 'Tmin_pair,Tmax_pair\n')


def _phase_qc(ccf_phase, dist, dt, picks_full, c_ref, ff_T=None):
    """Phase velocity for every picker's picks, then QC on the whole set.

    ccf_phase : lag trace from PHASE_STACK_TYPE (e.g. the linear stack);
    the CWT phase is measured on it at the group picks, which (with their
    SNR) come from the STACK_TYPE FTAN image.
    picks_full : {method: (per, gv, score, snr_nb)}. Returns the QC'd pick
    table (dict of aligned arrays) or None. Phase velocities are raw (no
    Hankel correction); the export applies it. ff_T: per-pair far-field
    period window (None = per-pick test). c_ref None: no phase (NaN,
    phase_ok False), group QC unchanged.
    """
    try:
        d_cwt = compute_cwt(
            ccf_phase, dist, dt, Tmin=cfg.TMIN,
            vmin=cfg.VG_MIN, vmax=cfg.VG_MAX, vave=cfg.VAVE)
        parts = []
        for method, (nper, gv, score, snr_nb) in picks_full.items():
            ph = phase_for_picks(d_cwt, nper, gv, dist, c_ref)
            with np.errstate(divide='ignore', invalid='ignore'):
                ratio = np.where(gv > 0, dist / (nper * gv), 0.0)
            ph.update({
                'group_velocity': gv.astype(float),
                'snr_nbG': np.asarray(snr_nb, dtype=float),
                'ratio_d_lambda': ratio,
                'pick_method': np.array([method] * len(nper)),
                'nominal_period': nper.astype(float),
                'score': score.astype(float),
            })
            parts.append(ph)
        p = {k: np.concatenate([q[k] for q in parts]) for k in parts[0]}
        if len(p['nominal_period']) == 0:
            return None
        return quality_control(
            p, dist,
            snr_min=cfg.QC_SNR_MIN,
            qc_vbounds=cfg.QC_VBOUNDS,
            farfield=cfg.QC_FARFIELD,
            band_edge_rungs=cfg.QC_BAND_EDGE_RUNGS,
            vave=cfg.VAVE,
            phase_jump=cfg.QC_PHASE_JUMP,
            phase_ridge=cfg.QC_PHASE_RIDGE,
            packet_periods=cfg.QC_PACKET_PERIODS,
            farfield_T=ff_T)
    except Exception as e:
        print(f'  Phase/QC failed: {e}')
        return None


def _write_phase_rows(fphase, p, dist, azi, baz, lag, comp):
    """One row per pick (all pickers) with raw phase and the QC verdict."""
    for i in range(len(p['nominal_period'])):
        fphase.write(
            f'{p["T_scale"][i]:.5f},{p["phase_velocity"][i]:.5f},'
            f'{p["T_centroid"][i]:.5f},{p["T_inst"][i]:.5f},'
            f'{p["T_scale"][i]:.5f},{p["group_velocity"][i]:.5f},'
            f'{p["N_ambiguity"][i]},{p["snr_nbG"][i]:.5f},'
            f'{p["ratio_d_lambda"][i]:.5f},'
            f'{azi:.2f},{baz:.2f},{dist:.3f},'
            f'{lag},{comp},{cfg.PHASE_STACK_TYPE},{p["pick_method"][i]},'
            f'{p["nominal_period"][i]:.5f},{p["score"][i]:.5f},'
            f'{int(p["group_ok"][i])},{int(p["phase_ok"][i])},'
            f'{p["group_killer"][i]},{p["phase_killer"][i]}\n')


def _write_export_rows(fexport, p, dist, lag, comp,
                       phase_bounds, group_bounds, gstack=None, ff_T=None):
    """Exported phase and group curves (one value per CWT period).

    stack_method is PHASE_STACK_TYPE for phase rows, gstack (default
    STACK_TYPE) for group.
    """
    ph, gr = export_curves(
        p, dist,
        phase_vbounds=cfg.EXPORT_PHASE_VBOUNDS,
        group_vbounds=cfg.EXPORT_GROUP_VBOUNDS,
        max_std=cfg.QC_MAX_STD,
        phase_ff_min=cfg.EXPORT_PHASE_FF_MIN,
        band_phase=cfg.EXPORT_BAND_PHASE,
        band_group=cfg.EXPORT_BAND_GROUP,
        phase_bounds=phase_bounds, group_bounds=group_bounds,
        hankel=cfg.DO_HANKEL)
    _write_curve_rows(fexport, (('phase', ph), ('group', gr)), dist, lag, comp,
                      gstack, ff_T)


def _write_curve_rows(fexport, curves, dist, lag, comp, gstack=None,
                      ff_T=None):
    """Export rows; Tmin_pair/Tmax_pair = per-pair far-field period
    window (nan when the per-pick test is used)."""
    stack = {'phase': cfg.PHASE_STACK_TYPE,
             'group': gstack or cfg.STACK_TYPE}
    tmin, tmax = ff_T if ff_T is not None else (np.nan, np.nan)
    for kind, cur in curves:
        for i in range(len(cur['period'])):
            why = cur['dropped_by'][i]
            fexport.write(
                f'{kind},{cur["period"][i]:.5f},{cur["velocity"][i]:.5f},'
                f'{cur["std"][i]:.5f},{int(cur["count"][i])},{why},'
                f'{int(cur["in_arm_band"][i])},{int(why == "")},'
                f'{dist:.3f},{lag},{comp},{stack[kind]},'
                f'{tmin:.4f},{tmax:.4f}\n')


def _write_products(CCFdata, grid, dist, dt, azi, baz, fout,
                    summary_panels, fexport=None, group_bounds=None,
                    ff_T=None):
    """Compute geometric-mean component products and write picks.

    grid : (per, vel) axes shared by all FTAN images in CCFdata.

    Products are FTAN-image products (all4 from pos+neg lags, ZZ-ZR and
    RR-RZ from sym), so there is no single trace to measure phase on:
    products get NO phase velocity and no rows in the per-pick phase CSV.
    Raw group picks go to the group CSV (fout); when fexport is given the
    group QC gates (SNR, vbounds, farfield, band edge on the nominal
    period) are applied with phase all-NaN and the exported group curve
    is written (kind=group rows only).
    """
    per, vel = grid
    products = []

    # 8-component product
    needed = {'ZZ', 'ZR', 'RZ', 'RR'}
    have_all = all(
        comp in CCFdata['FTAN']['pos'] and comp in CCFdata['FTAN']['neg']
        for comp in needed)
    if have_all:
        images = []
        for comp in ['ZZ', 'ZR', 'RZ', 'RR']:
            images.append(CCFdata['FTAN']['pos'][comp])
            images.append(CCFdata['FTAN']['neg'][comp])
        amp = np.prod(np.array(images), axis=0) ** (1.0 / 8)
        products.append(('all4', 'all2', amp))

    # Symmetric products
    if 'ZZ' in CCFdata['FTAN']['sym'] and 'ZR' in CCFdata['FTAN']['sym']:
        amp = (CCFdata['FTAN']['sym']['ZZ'] *
               CCFdata['FTAN']['sym']['ZR']) ** 0.5
        products.append(('ZZ-ZR', 'sym', amp))

    if 'RR' in CCFdata['FTAN']['sym'] and 'RZ' in CCFdata['FTAN']['sym']:
        amp = (CCFdata['FTAN']['sym']['RR'] *
               CCFdata['FTAN']['sym']['RZ']) ** 0.5
        products.append(('RR-RZ', 'sym', amp))

    ccf_ref = CCFdata['ccf']['sym'].get('ZZ')  # SNR reference trace

    for comp_name, lag_name, amp in products:
        parts = []
        for pick_method in cfg.PICK_METHODS:
            if pick_method == 'argmax':
                nper, gv, score = cwt.extract_dispersion(
                    amp, per, vel, dist,
                    vmax=cfg.VG_MAX, maxgap=cfg.MAXGAP,
                    minlambda=cfg.MINLAMBDA, min_seg=cfg.MIN_SEG)
            elif pick_method == 'topology':
                nper, gv, score = cwt.extract_curves_topology(
                    amp, per, vel, limit=cfg.TOPOLOGY_LIMIT)
            else:
                continue

            nper = np.atleast_1d(nper)
            gv = np.atleast_1d(gv)
            score = np.atleast_1d(score)

            if len(nper) == 0 or ccf_ref is None:
                continue

            snr_nb, snr_bb = cwt.nb_filt_gauss(
                ccf_ref, dt, 1.0 / nper, dist,
                alpha=cfg.SNR_ALPHA, vmin=cfg.VG_MIN, vmax=cfg.VG_MAX,
                snr_gap_periods=cfg.SNR_GAP_PERIODS,
                snr_min_noise_s=cfg.SNR_MIN_NOISE_S)

            for iii in range(len(nper)):
                if nper[iii] == 0:
                    continue
                slambda = nper[iii] * gv[iii]
                ratio = dist / slambda if slambda > 0 else 0
                line = (f'{nper[iii]:.5f},{gv[iii]:.5f},{score[iii]:.5f},'
                        f'{snr_nb[iii]:.5f},{snr_bb:.5f},{ratio:.5f},'
                        f'{azi:.2f},{baz:.2f},{dist:.3f},'
                        f'{lag_name},{comp_name},{cfg.STACK_TYPE},{pick_method}\n')
                fout.write(line)

            ok = nper > 0
            with np.errstate(divide='ignore', invalid='ignore'):
                ratio = np.where(gv > 0, dist / (nper * gv), 0.0)
            parts.append({
                'group_velocity': gv[ok].astype(float),
                'phase_velocity': np.full(ok.sum(), np.nan),
                'snr_nbG': np.asarray(snr_nb, dtype=float)[ok],
                'ratio_d_lambda': ratio[ok],
                'T_scale': nper[ok].astype(float),
                'pick_method': np.array([pick_method] * ok.sum()),
            })

        if fexport is not None and parts:
            q = {k: np.concatenate([x[k] for x in parts]) for k in parts[0]}
            q = quality_control(
                q, dist, snr_min=cfg.QC_SNR_MIN, qc_vbounds=cfg.QC_VBOUNDS,
                farfield=cfg.QC_FARFIELD,
                band_edge_rungs=cfg.QC_BAND_EDGE_RUNGS, vave=cfg.VAVE,
                farfield_T=ff_T)
            _, gr = export_curves(
                q, dist, group_vbounds=cfg.EXPORT_GROUP_VBOUNDS,
                max_std=cfg.QC_MAX_STD, band_group=cfg.EXPORT_BAND_GROUP,
                group_bounds=group_bounds, hankel=False)
            _write_curve_rows(fexport, (('group', gr),), dist, lag_name,
                              comp_name, ff_T=ff_T)

        plot_comps = getattr(cfg, 'PLOT_COMPONENTS', None)
        if not plot_comps or comp_name in plot_comps:
            summary_panels.append({
                'comp': comp_name, 'lag': lag_name,
                'amp': amp, 'per': per, 'vel': vel,
                'picks_argmax': None, 'picks_topo': None,
                'picks_qc': None, 'phase_picks': None,
            })
        print(f'  Done: product {comp_name}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='CWT dispersion picking for one station pair')
    parser.add_argument('h5_file', help='Path to the H5 cross-correlation file')
    parser.add_argument('--config', default=None,
                        help='Path to YAML config file (e.g. configs/geonat.yaml)')
    args = parser.parse_args()

    if args.config:
        cfg.load_yaml(args.config)

    process_pair(args.h5_file)
