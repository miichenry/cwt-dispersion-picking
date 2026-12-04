#!/usr/bin/env python3
"""
Main per-pair processing script for CWT-based dispersion picking.

Usage:
    python pick_dispersion.py [--config configs/geonat.yaml] <h5_file>

Reads a NoisePy stacked cross-correlation H5 file and:
1. Computes CWT/FTAN images for all components and lag types
2. Picks group velocity (argmax + topology) with COI filtering
3. Computes geometric-mean component products
4. Measures phase velocity (Bensen et al. 2007) if enabled
5. Runs the full QC pipeline (SNR, farfield, band-edge, c>U, dedupe, ridge)
6. Exports aggregated medians (one value per CWT period)
7. Writes raw picks to CSV, aggregated exports to separate files
8. Generates detailed diagnostic FTAN figures
"""

import sys
import os
import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')

import config as cfg
import cwt_dispersion as cwt
from phase_velocity import (compute_cwt, phase_for_picks,
                            hankel_correction)
from quality_control import quality_control, aggregate_per_period
from plotting import plot_ftan_diagnostic, plot_pair_summary


def read_h5(sfile, stack_type, components):
    """Read cross-correlation data from an H5 file."""
    import pyasdf
    with pyasdf.ASDFDataSet(sfile, mode='r') as ds:
        dtype = stack_type
        ref = ds.auxiliary_data[dtype]['ZZ']
        meta = {
            'maxlag': ref.parameters['maxlag'],
            'dist': ref.parameters['dist'],
            'dt': ref.parameters['dt'],
            'azi': ref.parameters['azi'],
            'baz': ref.parameters['baz'],
        }
        data = {}
        for comp in components:
            try:
                data[comp] = ds.auxiliary_data[dtype][comp].data[:]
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


def load_reference():
    """Load phase-velocity reference curve(s) from config."""
    c_ref = None
    if cfg.DO_PHASE and cfg.PHASE_REF_FILE and os.path.exists(cfg.PHASE_REF_FILE):
        import pandas as pd
        from scipy.interpolate import interp1d
        ref_df = pd.read_csv(cfg.PHASE_REF_FILE)
        c_ref = interp1d(ref_df['period'], ref_df['phase_velocity'],
                         bounds_error=False, fill_value=np.nan)

        # Attach fallback reference if configured
        if cfg.PHASE_REF_FALLBACK and os.path.exists(cfg.PHASE_REF_FALLBACK):
            fb_df = pd.read_csv(cfg.PHASE_REF_FALLBACK)
            fb = interp1d(fb_df['period'], fb_df['phase_velocity'],
                          bounds_error=False, fill_value=np.nan)
            c_ref.fallback = fb

    return c_ref


_fig_count = 0  # global across all process_pair calls within one SLURM task


def process_pair(sfile):
    """Process one H5 file: FTAN, pick, phase, QC, export, plot."""
    global _fig_count

    # Parse station pair name
    fname = os.path.basename(sfile)
    tmp = fname.split('_')
    station1 = tmp[0]
    spair = tmp[0] + '_' + tmp[1].replace('.h5', '')

    # Create output directories
    for d in [cfg.OUTPUT_DISP, cfg.OUTPUT_FIGS, cfg.OUTPUT_MERGED]:
        os.makedirs(d, exist_ok=True)
    if cfg.DO_PHASE:
        os.makedirs(cfg.OUTPUT_PHASE, exist_ok=True)

    # Read data
    meta, raw_data = read_h5(sfile, cfg.STACK_TYPE, cfg.COMPONENTS)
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

    # Phase picks file (raw)
    fphase = None
    if cfg.DO_PHASE:
        phase_file = os.path.join(cfg.OUTPUT_PHASE, spair + '_phase.csv')
        fphase = open(phase_file, 'w')
        fphase.write('period,phase_velocity,T_centroid,T_inst,T_scale,'
                     'group_velocity,N_ambiguity,snr_nbG,ratio_d_lambda,'
                     'azimuth,backazimuth,distance,'
                     'lag,component,stack_method,pick_method\n')

    c_ref = load_reference()

    # Storage for FTAN images and picks
    CCFdata = {'ccf': {}, 'FTAN': {}, 'coi': {}}
    for lag in ['neg', 'pos', 'sym']:
        CCFdata['ccf'][lag] = {}
        CCFdata['FTAN'][lag] = {}
        CCFdata['coi'][lag] = {}

    summary_panels = []

    # Collect all picks for QC (per component/lag)
    all_qc_tables = []

    # ── Process each component ──────────────────────────────────────────
    for comp in cfg.COMPONENTS:
        if comp not in raw_data:
            print(f'  Skipping {comp} (not in H5)')
            continue

        lags = split_lags(raw_data[comp], dt, maxlag)
        for lag_name, ccf_lag in lags.items():
            CCFdata['ccf'][lag_name][comp] = ccf_lag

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

            # Pick with both methods
            picks_by_method = {}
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
                    nper, gv, score, vel, coi, dist, dt)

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

                # Write raw group picks to CSV
                for iii in range(len(nper)):
                    if nper[iii] == 0:
                        continue
                    slambda = nper[iii] * gv[iii]
                    ratio = dist / slambda if slambda > 0 else 0
                    line = (f'{nper[iii]:.1f},{gv[iii]:.2f},{score[iii]:.2f},'
                            f'{snr_nb[iii]:.2f},{snr_bb:.2f},{ratio:.1f},'
                            f'{azi:.2f},{baz:.2f},{dist:.3f},'
                            f'{lag},{comp},{cfg.STACK_TYPE},{pick_method}\n')
                    fout.write(line)

                # Phase velocity measurement
                if (cfg.DO_PHASE and pick_method == 'argmax' and
                        len(nper) > 0 and c_ref is not None):
                    _do_phase(ccf_lag, dist, dt, nper, gv, score, snr_nb,
                              c_ref, azi, baz, lag, comp, fphase,
                              all_qc_tables)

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
                phase_plot = None
                if cfg.DO_PHASE and c_ref is not None and 'argmax' in picks_by_method:
                    pam = picks_by_method.get('argmax', ([], []))
                    if len(pam[0]) > 0:
                        try:
                            d_cwt = compute_cwt(
                                ccf_lag, dist, dt, Tmin=cfg.TMIN,
                                vmin=cfg.VG_MIN, vmax=cfg.VG_MAX,
                                vave=cfg.VAVE)
                            ph = phase_for_picks(
                                d_cwt, pam[0], pam[1], dist, c_ref)
                            ok = np.isfinite(ph['phase_velocity'])
                            if ok.any():
                                phase_plot = (
                                    ph['T_scale'][ok],
                                    ph['phase_velocity'][ok])
                        except Exception:
                            pass

                plot_ftan_diagnostic(
                    spair, dist, comp, lag, cfg.STACK_TYPE,
                    amp, per, vel,
                    picks_argmax=picks_by_method.get('argmax'),
                    picks_topo=picks_by_method.get('topology'),
                    picks_qc=picks_by_method.get('argmax'),
                    phase_picks=phase_plot,
                    farfield_factor=cfg.QC_FARFIELD[0],
                    output_dir=cfg.OUTPUT_FIGS,
                    extra_info={
                        'stack': cfg.STACK_TYPE,
                        'Tmin': cfg.TMIN,
                        'n_argmax': len(picks_by_method.get('argmax', ([], []))[0]),
                        'n_topo': len(picks_by_method.get('topology', ([], []))[0])},
                )
                _fig_count += 1

            if lag == 'sym' and comp in ['ZZ', 'RR', 'TT']:
                summary_panels.append({
                    'comp': comp, 'lag': lag,
                    'amp': amp, 'per': per, 'vel': vel,
                    'picks_argmax': picks_by_method.get('argmax'),
                    'picks_topo': picks_by_method.get('topology'),
                    'picks_qc': picks_by_method.get('argmax'),
                    'phase_picks': None,
                })

        print(f'  Done: {comp}')

    # ── Component products ──────────────────────────────────────────────
    if cfg.DO_PRODUCTS:
        _write_products(CCFdata, per, vel, dist, dt, azi, baz,
                        fout, summary_panels)

    fout.close()
    print(f'Wrote group picks: {dcfile}')

    if cfg.DO_PHASE and fphase is not None:
        fphase.close()
        print(f'Wrote phase picks: {phase_file}')

    # Summary figure (off by default; set plot_summary: true in YAML)
    if getattr(cfg, 'PLOT_SUMMARY', False) and summary_panels:
        plot_pair_summary(spair, dist, cfg.STACK_TYPE,
                          summary_panels, output_dir=cfg.OUTPUT_FIGS)


def _do_phase(ccf_lag, dist, dt, nper, gv, score, snr_nb,
              c_ref, azi, baz, lag, comp, fphase, all_qc_tables):
    """Measure phase velocity and write to file."""
    try:
        d_cwt = compute_cwt(
            ccf_lag, dist, dt, Tmin=cfg.TMIN,
            vmin=cfg.VG_MIN, vmax=cfg.VG_MAX, vave=cfg.VAVE)
        ph = phase_for_picks(d_cwt, nper, gv, dist, c_ref)

        # Hankel correction
        if cfg.DO_HANKEL:
            ok = np.isfinite(ph['phase_velocity'])
            if ok.any():
                ph['phase_velocity'] = hankel_correction(
                    ph['phase_velocity'], ph['T_scale'], dist)

        # Build QC table for this batch
        qc_table = {
            'group_velocity': gv.astype(float),
            'phase_velocity': ph['phase_velocity'],
            'snr_nbG': snr_nb.astype(float),
            'ratio_d_lambda': np.array([
                dist / (nper[i] * gv[i]) if gv[i] > 0 else 0
                for i in range(len(nper))], dtype=float),
            'pick_method': np.array(['argmax'] * len(nper)),
            'nominal_period': nper.astype(float),
            'score': score.astype(float),
            'T_scale': ph['T_scale'],
            'scale_j': ph['scale_j'],
        }

        # Run QC
        qc_table = quality_control(
            qc_table, dist,
            snr_min=cfg.QC_SNR_MIN,
            qc_vbounds=cfg.QC_VBOUNDS,
            farfield=cfg.QC_FARFIELD,
            band_edge_rungs=cfg.QC_BAND_EDGE_RUNGS,
            vave=cfg.VAVE,
            phase_jump=cfg.QC_PHASE_JUMP,
            phase_ridge=cfg.QC_PHASE_RIDGE,
            packet_periods=cfg.QC_PACKET_PERIODS)

        all_qc_tables.append(qc_table)

        # Write phase picks (raw, before QC -- QC flags are in the table)
        for iii in range(len(nper)):
            c_val = ph['phase_velocity'][iii]
            if not np.isfinite(c_val) or c_val <= 0:
                continue
            slambda = nper[iii] * gv[iii]
            ratio = dist / slambda if slambda > 0 else 0
            line = (
                f'{ph["T_scale"][iii]:.3f},'
                f'{c_val:.4f},'
                f'{ph["T_centroid"][iii]:.3f},'
                f'{ph["T_inst"][iii]:.3f},'
                f'{ph["T_scale"][iii]:.3f},'
                f'{gv[iii]:.4f},'
                f'{ph["N_ambiguity"][iii]},'
                f'{snr_nb[iii]:.2f},{ratio:.1f},'
                f'{azi:.2f},{baz:.2f},{dist:.3f},'
                f'{lag},{comp},{cfg.STACK_TYPE},argmax\n')
            fphase.write(line)

    except Exception as e:
        print(f'  Phase failed for {comp}/{lag}: {e}')


def _write_products(CCFdata, per, vel, dist, dt, azi, baz, fout,
                    summary_panels):
    """Compute geometric-mean component products and write picks."""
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

    for comp_name, lag_name, amp in products:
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
                continue

            ccf_ref = CCFdata['ccf']['sym'].get('ZZ')
            if ccf_ref is None:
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
                line = (f'{nper[iii]:.1f},{gv[iii]:.2f},{score[iii]:.2f},'
                        f'{snr_nb[iii]:.2f},{snr_bb:.2f},{ratio:.1f},'
                        f'{azi:.2f},{baz:.2f},{dist:.3f},'
                        f'{lag_name},{comp_name},{cfg.STACK_TYPE},{pick_method}\n')
                fout.write(line)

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
