#!/usr/bin/env python3
"""
Main per-pair processing script for CWT-based dispersion picking.

Usage:
    python pick_dispersion.py <h5_file>

Reads a NoisePy stacked cross-correlation H5 file and:
1. Computes CWT/FTAN images for all components and lag types
2. Picks group velocity (argmax + topology)
3. Computes geometric-mean component products
4. Measures phase velocity (Bensen et al. 2007) if enabled
5. Writes group picks to CSV, phase picks to separate CSV
6. Generates detailed diagnostic FTAN figures
"""

import sys
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')

import config as cfg
import cwt_dispersion as cwt
from phase_velocity import (compute_cwt, phase_for_picks,
                            hankel_correction, build_reference_curve)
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


def process_pair(sfile):
    """Process one H5 file: FTAN, pick, phase, plot, write."""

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

    # Check if output already exists
    dcfile = os.path.join(cfg.OUTPUT_DISP, spair + '_group_all.csv')

    # Read data
    meta, raw_data = read_h5(sfile, cfg.STACK_TYPE, cfg.COMPONENTS)
    dist = meta['dist']
    dt = meta['dt']
    maxlag = meta['maxlag']
    azi = meta['azi']
    baz = meta['baz']

    print(f'Processing {spair}  dist={dist:.3f} km')

    # Open CSV for group-velocity picks
    fout = open(dcfile, 'w')
    fout.write('inst_period,group_velocity,score,snr_nbG,snr_bb,'
               'ratio_d_lambda,azimuth,backazimuth,distance,'
               'lag,component,stack_method,pick_method\n')

    # Phase picks file
    if cfg.DO_PHASE:
        phase_file = os.path.join(cfg.OUTPUT_PHASE, spair + '_phase.csv')
        fphase = open(phase_file, 'w')
        fphase.write('period,phase_velocity,T_centroid,T_inst,T_scale,'
                     'group_velocity,N_ambiguity,snr_nbG,ratio_d_lambda,'
                     'azimuth,backazimuth,distance,'
                     'lag,component,stack_method,pick_method\n')

    # Load phase-velocity reference if available
    c_ref = None
    if cfg.DO_PHASE and cfg.PHASE_REF_FILE and os.path.exists(cfg.PHASE_REF_FILE):
        from scipy.interpolate import interp1d
        import pandas as pd
        ref_df = pd.read_csv(cfg.PHASE_REF_FILE)
        c_ref = interp1d(ref_df['period'], ref_df['phase_velocity'],
                         bounds_error=False, fill_value=np.nan)

    # Storage for FTAN images and picks (for products and figures)
    CCFdata = {'ccf': {}, 'FTAN': {}}
    for lag in ['neg', 'pos', 'sym']:
        CCFdata['ccf'][lag] = {}
        CCFdata['FTAN'][lag] = {}

    summary_panels = []  # for the summary figure
    fig_count = 0

    # ── Process each component ──────────────────────────────────────────
    for comp in cfg.COMPONENTS:
        if comp not in raw_data:
            print(f'  Skipping {comp} (not in H5)')
            continue

        # Split into lags
        lags = split_lags(raw_data[comp], dt, maxlag)
        for lag_name, ccf_lag in lags.items():
            CCFdata['ccf'][lag_name][comp] = ccf_lag

        # Process each lag
        for lag in cfg.LAG_TYPES:
            ccf_lag = CCFdata['ccf'][lag][comp]

            # Compute FTAN image
            try:
                amp, per, vel = cwt.get_disp_image(
                    ccf_lag, dist, dt,
                    Tmin=cfg.TMIN, dT=cfg.DT_PERIOD,
                    vmin=cfg.VG_MIN, vmax=cfg.VG_MAX, dvel=cfg.DVEL)
            except ValueError as e:
                print(f'  FTAN failed for {comp}/{lag}: {e}')
                continue

            CCFdata['FTAN'][lag][comp] = amp

            # Pick with both methods
            picks_by_method = {}
            for pick_method in cfg.PICK_METHODS:
                if pick_method == 'argmax':
                    nper, gv, score = cwt.extract_dispersion(
                        amp, per, vel, dist,
                        vmax=cfg.VG_MAX, maxgap=cfg.MAXGAP,
                        minlambda=cfg.MINLAMBDA)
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

                # SNR
                snr_nb, snr_bb = cwt.nb_filt_gauss(
                    ccf_lag, dt, 1.0 / nper, dist, alpha=cfg.SNR_ALPHA,
                    vmin=cfg.VG_MIN, vmax=cfg.VG_MAX)

                picks_by_method[pick_method] = (nper.copy(), gv.copy())

                # Write group picks to CSV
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
                    try:
                        d_cwt = compute_cwt(
                            ccf_lag, dist, dt, Tmin=cfg.TMIN,
                            vmin=cfg.VG_MIN, vmax=cfg.VG_MAX, vave=cfg.VAVE)
                        ph = phase_for_picks(d_cwt, nper, gv, dist, c_ref)

                        # Apply Hankel correction
                        if cfg.DO_HANKEL:
                            ok = np.isfinite(ph['phase_velocity'])
                            if ok.any():
                                ph['phase_velocity'] = hankel_correction(
                                    ph['phase_velocity'], ph['T_scale'], dist)

                        # Write phase picks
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
                                f'{lag},{comp},{cfg.STACK_TYPE},{pick_method}\n')
                            fphase.write(line)
                    except Exception as e:
                        print(f'  Phase failed for {comp}/{lag}: {e}')

            # ── Diagnostic figure ───────────────────────────────────────
            if cfg.PLOT_FTAN and (cfg.MAX_FIGS == 0 or fig_count < cfg.MAX_FIGS):
                # Compute SNR for the full period range
                snr_per = per[per > 0]
                snr_vals, _ = cwt.nb_filt_gauss(
                    ccf_lag, dt, 1.0 / snr_per, dist,
                    alpha=cfg.SNR_ALPHA,
                    vmin=cfg.VG_MIN, vmax=cfg.VG_MAX)

                # Phase picks for plotting (from argmax)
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
                    picks_qc=picks_by_method.get('argmax'),  # argmax as main
                    snr_values=snr_vals,
                    snr_periods=snr_per,
                    phase_picks=phase_plot,
                    farfield_factor=cfg.FARFIELD_MIN,
                    snr_thresh=cfg.SNR_THRESH,
                    output_dir=cfg.OUTPUT_FIGS,
                    extra_info={'stack': cfg.STACK_TYPE,
                                'Tmin': cfg.TMIN,
                                f'n_argmax': len(picks_by_method.get('argmax', ([], []))[0]),
                                f'n_topo': len(picks_by_method.get('topology', ([], []))[0])},
                )
                fig_count += 1

            # Collect for summary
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

    if cfg.DO_PHASE:
        fphase.close()
        print(f'Wrote phase picks: {phase_file}')

    # Summary figure
    if cfg.PLOT_FTAN and summary_panels:
        plot_pair_summary(spair, dist, cfg.STACK_TYPE,
                          summary_panels, output_dir=cfg.OUTPUT_FIGS)
        print(f'Wrote summary figure: {spair}_summary.png')


def _write_products(CCFdata, per, vel, dist, dt, azi, baz, fout,
                    summary_panels):
    """Compute geometric-mean component products and write picks."""

    products = []

    # 8-component product: (ZZ_pos * ZZ_neg * ZR_pos * ZR_neg * RZ_pos * RZ_neg * RR_pos * RR_neg)^(1/8)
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

    # ZZ*ZR symmetric product
    if ('ZZ' in CCFdata['FTAN']['sym'] and 'ZR' in CCFdata['FTAN']['sym']):
        amp = (CCFdata['FTAN']['sym']['ZZ'] *
               CCFdata['FTAN']['sym']['ZR']) ** 0.5
        products.append(('ZZ-ZR', 'sym', amp))

    # RR*RZ symmetric product
    if ('RR' in CCFdata['FTAN']['sym'] and 'RZ' in CCFdata['FTAN']['sym']):
        amp = (CCFdata['FTAN']['sym']['RR'] *
               CCFdata['FTAN']['sym']['RZ']) ** 0.5
        products.append(('RR-RZ', 'sym', amp))

    for comp_name, lag_name, amp in products:
        for pick_method in cfg.PICK_METHODS:
            if pick_method == 'argmax':
                nper, gv, score = cwt.extract_dispersion(
                    amp, per, vel, dist,
                    vmax=cfg.VG_MAX, maxgap=cfg.MAXGAP,
                    minlambda=cfg.MINLAMBDA)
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

            # Use ZZ symmetric for SNR
            ccf_ref = CCFdata['ccf']['sym'].get('ZZ')
            if ccf_ref is None:
                continue
            snr_nb, snr_bb = cwt.nb_filt_gauss(
                ccf_ref, dt, 1.0 / nper, dist,
                alpha=cfg.SNR_ALPHA, vmin=cfg.VG_MIN, vmax=cfg.VG_MAX)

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

        # Add to summary panels
        summary_panels.append({
            'comp': comp_name, 'lag': lag_name,
            'amp': amp, 'per': per, 'vel': vel,
            'picks_argmax': None, 'picks_topo': None,
            'picks_qc': None, 'phase_picks': None,
        })

        print(f'  Done: product {comp_name}')


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('Usage: python pick_dispersion.py <h5_file>')
        sys.exit(1)
    process_pair(sys.argv[1])
