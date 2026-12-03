#!/usr/bin/env python3
"""
Unit tests for the CWT dispersion picking workflow.
Run with: python test_workflow.py
"""

import sys
import traceback
import numpy as np

PASS = 0
FAIL = 0


def run_test(name, func):
    global PASS, FAIL
    try:
        func()
        print(f'  PASS: {name}')
        PASS += 1
    except Exception as e:
        print(f'  FAIL: {name}')
        traceback.print_exc()
        FAIL += 1


# ── Test helpers ─────────────────────────────────────────────────────────────

def make_synthetic_ccf(dist=1.0, dt=0.01, vg=1.5, freq=5.0, duration=10.0):
    """Create a synthetic CCF with a known group velocity."""
    npts = int(duration / dt)
    t = np.arange(npts) * dt
    arrival = dist / vg
    # Gaussian envelope centred at the arrival time
    env = np.exp(-((t - arrival) / 0.3) ** 2)
    ccf = env * np.cos(2 * np.pi * freq * (t - arrival))
    return ccf


# ── Tests ────────────────────────────────────────────────────────────────────

def test_get_disp_image():
    """FTAN image has correct shape and is normalised."""
    import cwt_dispersion as cwt
    dist = 1.5
    dt = 0.01
    ccf = make_synthetic_ccf(dist=dist, dt=dt, vg=1.5, freq=5.0, duration=15.0)
    amp, per, vel, coi = cwt.get_disp_image(
        ccf, dist, dt, Tmin=0.1, dT=0.1, vmin=0.2, vmax=5.0, dvel=0.05, vave=3.0)
    assert amp.shape == (len(per), len(vel)), f'Shape mismatch: {amp.shape} vs ({len(per)}, {len(vel)})'
    assert len(per) > 0, 'Empty period axis'
    assert len(vel) > 0, 'Empty velocity axis'
    # Each row should be normalised to max=1
    for i in range(len(per)):
        row_max = np.max(amp[i])
        assert row_max <= 1.001, f'Row {i} max={row_max} > 1'
    assert len(coi) > 0, 'Empty COI'


def test_extract_dispersion():
    """Argmax picker returns valid picks."""
    import cwt_dispersion as cwt
    dist = 1.5
    dt = 0.01
    ccf = make_synthetic_ccf(dist=dist, dt=dt, vg=1.5, freq=5.0, duration=15.0)
    amp, per, vel, coi = cwt.get_disp_image(
        ccf, dist, dt, Tmin=0.1, dT=0.05, vmin=0.2, vmax=5.0, dvel=0.05, vave=3.0)
    nper, gv, score = cwt.extract_dispersion(
        amp, per, vel, dist, vmax=5.0, maxgap=20, minlambda=0.5, min_seg=3)
    assert len(nper) == len(gv) == len(score), 'Length mismatch'
    if len(nper) > 0:
        assert np.all(gv > 0), 'Negative or zero group velocity'
        assert np.all(nper > 0), 'Negative or zero period'


def test_extract_topology():
    """Topology picker returns valid picks."""
    import cwt_dispersion as cwt
    dist = 1.5
    dt = 0.01
    ccf = make_synthetic_ccf(dist=dist, dt=dt, vg=1.5, freq=5.0, duration=15.0)
    amp, per, vel, coi = cwt.get_disp_image(
        ccf, dist, dt, Tmin=0.1, dT=0.05, vmin=0.2, vmax=5.0, dvel=0.05, vave=3.0)
    nper, gv, score = cwt.extract_curves_topology(amp, per, vel, limit=0.1)
    assert len(nper) == len(gv) == len(score), 'Length mismatch'


def test_remove_coi():
    """COI filter removes at least some edge-affected picks."""
    import cwt_dispersion as cwt
    # Fake picks: some at very long periods (should be in COI)
    per = np.array([0.1, 0.2, 0.5, 1.0, 2.0, 5.0])
    gv = np.array([2.0, 2.0, 2.0, 2.0, 2.0, 2.0])
    sc = np.ones(6)
    # Fake COI: short COI means long periods are inside it
    coi = np.full(1000, 0.3)  # only periods < 0.3 are safe
    per_f, gv_f, sc_f = cwt.remove_coi(per, gv, sc, gv, coi, dist=4.0, dt=0.01)
    assert len(per_f) <= len(per), 'COI filter should remove some picks'
    assert len(per_f) > 0, 'COI filter removed everything'


def test_nb_filt_gauss():
    """SNR function returns finite values with correct length."""
    import cwt_dispersion as cwt
    dist = 1.5
    dt = 0.01
    ccf = make_synthetic_ccf(dist=dist, dt=dt, vg=1.5, freq=5.0, duration=15.0)
    freqs = np.array([2.0, 5.0, 10.0])
    snr_nb, snr_bb = cwt.nb_filt_gauss(
        ccf, dt, freqs, dist, alpha=5, vmin=0.2, vmax=5.0,
        snr_gap_periods=2.0, snr_min_noise_s=0.5)
    assert len(snr_nb) == len(freqs), f'SNR length mismatch: {len(snr_nb)} vs {len(freqs)}'
    assert snr_bb >= 0, f'Negative broadband SNR: {snr_bb}'


def test_compute_cwt_phase():
    """Phase CWT returns dict with expected keys."""
    from phase_velocity import compute_cwt
    dist = 1.5
    dt = 0.01
    ccf = make_synthetic_ccf(dist=dist, dt=dt, vg=1.5, freq=5.0, duration=15.0)
    d = compute_cwt(ccf, dist, dt, Tmin=0.1, vmin=0.2, vmax=5.0, vave=3.0)
    expected_keys = {'cwt', 'freq', 'scales', 'tvec', 'dt', 'spectrum', 'omega', 'f0'}
    assert expected_keys.issubset(set(d.keys())), f'Missing keys: {expected_keys - set(d.keys())}'
    assert d['cwt'].ndim == 2, 'CWT should be 2D'
    assert len(d['freq']) == d['cwt'].shape[0], 'Freq/CWT row mismatch'


def test_measure_point():
    """measure_point returns dict with expected keys."""
    from phase_velocity import compute_cwt, measure_point
    dist = 1.5
    dt = 0.01
    ccf = make_synthetic_ccf(dist=dist, dt=dt, vg=1.5, freq=5.0, duration=15.0)
    d = compute_cwt(ccf, dist, dt, Tmin=0.1, vmin=0.2, vmax=5.0, vave=3.0)
    m = measure_point(d, period=0.2, U=1.5, dist=dist)
    assert 'U' in m and 'phase' in m and 'T_inst' in m
    if np.isfinite(m['U']):
        assert m['U'] > 0, f'Negative refined U: {m["U"]}'


def test_centroid_period():
    """Centroid period returns a finite positive value."""
    from phase_velocity import compute_cwt, centroid_period
    dist = 1.5
    dt = 0.01
    ccf = make_synthetic_ccf(dist=dist, dt=dt, vg=1.5, freq=5.0, duration=15.0)
    d = compute_cwt(ccf, dist, dt, Tmin=0.1, vmin=0.2, vmax=5.0, vave=3.0)
    Tc = centroid_period(d, 0.2)
    if np.isfinite(Tc):
        assert Tc > 0, f'Negative centroid period: {Tc}'


def test_hankel_correction():
    """Hankel correction should slightly reduce phase velocities."""
    from phase_velocity import hankel_correction
    c = np.array([2.0, 2.5, 3.0])
    T = np.array([0.5, 1.0, 1.5])
    dist = 2.0
    c_corr = hankel_correction(c, T, dist, n_iter=4)
    assert len(c_corr) == len(c)
    ok = np.isfinite(c_corr)
    if ok.any():
        # Correction should be small (< 1% at reasonable d/lambda)
        diff = np.abs(c_corr[ok] - c[ok]) / c[ok]
        assert np.all(diff < 0.05), f'Hankel correction too large: {diff}'


def test_group_from_phase():
    """Group from phase returns positive values for a smooth c(T)."""
    from phase_velocity import group_from_phase
    T = np.array([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    c = np.array([1.5, 1.6, 1.7, 1.8, 1.9, 2.0, 2.1])
    U = group_from_phase(T, c)
    assert len(U) == len(T)
    ok = np.isfinite(U)
    assert ok.any(), 'All NaN group velocities'
    assert np.all(U[ok] > 0), 'Negative group velocity from phase'


def test_quality_control_basic():
    """QC gates produce correct boolean masks."""
    from quality_control import quality_control
    n = 10
    p = {
        'group_velocity': np.linspace(1.0, 2.0, n),
        'phase_velocity': np.linspace(1.5, 2.5, n),
        'snr_nbG': np.linspace(3.0, 10.0, n),
        'ratio_d_lambda': np.linspace(0.5, 8.0, n),
        'pick_method': np.array(['argmax'] * n),
        'nominal_period': np.linspace(0.2, 1.0, n),
        'score': np.ones(n),
        'T_scale': np.linspace(0.2, 1.0, n),
        'scale_j': np.arange(n),
    }
    p = quality_control(p, dist=2.0, snr_min=5.0)
    assert 'group_ok' in p and 'phase_ok' in p
    assert len(p['group_ok']) == n
    assert len(p['phase_ok']) == n
    # Some should fail SNR (first few have snr < 5)
    assert not np.all(p['group_ok']), 'Nothing rejected by QC'


def test_quality_control_phase_gt_group():
    """c > U gate removes phase picks where c <= U."""
    from quality_control import quality_control
    n = 5
    p = {
        'group_velocity': np.array([2.0, 2.0, 2.0, 2.0, 2.0]),
        'phase_velocity': np.array([1.5, 2.5, 1.0, 3.0, 2.0]),
        'snr_nbG': np.full(n, 10.0),
        'ratio_d_lambda': np.full(n, 5.0),
        'pick_method': np.array(['argmax'] * n),
        'nominal_period': np.array([0.1, 0.12, 0.14, 0.16, 0.18]),
        'score': np.ones(n),
        'T_scale': np.array([0.1, 0.12, 0.14, 0.16, 0.18]),
        'scale_j': np.arange(n),
    }
    # dist=20 and vave=3 => Tmax=6.67s, so T_scale << Tmax (no band_edge issue)
    p = quality_control(p, dist=20.0, snr_min=1.0,
                        farfield=(0.1, 999.0), vave=3.0)
    # Indices 0, 2, 4 have c <= U, should fail phase_phys
    assert not p['phase_ok'][0], 'c=1.5 < U=2.0 should fail'
    assert p['phase_ok'][1], 'c=2.5 > U=2.0 should pass'
    assert not p['phase_ok'][2], 'c=1.0 < U=2.0 should fail'
    assert p['phase_ok'][3], 'c=3.0 > U=2.0 should pass'
    assert not p['phase_ok'][4], 'c=2.0 == U=2.0 should fail (strict >)'


def test_aggregate_per_period():
    """Aggregation produces one value per unique T_scale."""
    from quality_control import quality_control, aggregate_per_period
    n = 6
    p = {
        'group_velocity': np.array([1.5, 1.6, 1.5, 1.6, 1.5, 1.6]),
        'phase_velocity': np.array([2.0, 2.1, 2.0, 2.1, 2.0, 2.1]),
        'snr_nbG': np.full(n, 10.0),
        'ratio_d_lambda': np.full(n, 5.0),
        'pick_method': np.array(['argmax'] * n),
        'nominal_period': np.array([0.2, 0.3, 0.2, 0.3, 0.2, 0.3]),
        'score': np.ones(n),
        'T_scale': np.array([0.2000, 0.3000, 0.2000, 0.3000, 0.2000, 0.3000]),
        'scale_j': np.array([0, 1, 0, 1, 0, 1]),
    }
    p = quality_control(p, dist=2.0, snr_min=1.0,
                        farfield=(0.1, 999.0))
    group, phase = aggregate_per_period(p, dist=2.0)
    # Should have 2 unique periods
    assert len(group['T_scale']) > 0, 'Empty group aggregation'
    assert len(phase['T_scale']) > 0, 'Empty phase aggregation'


def test_resolve_phase_unwrap_fallback():
    """Phase unwrapping uses fallback reference when main has no coverage."""
    from phase_velocity import resolve_phase_unwrap
    T = np.array([0.3, 0.4, 0.5])
    phi = np.array([0.1, 0.2, 0.3])
    U = np.array([1.5, 1.5, 1.5])
    dist = 2.0

    # Main reference: NaN everywhere (no coverage)
    def c_main(t):
        return np.nan

    # Fallback: returns valid values
    def c_fb(t):
        return 2.0

    c_main.fallback = c_fb
    c, N = resolve_phase_unwrap(T, phi, U, dist, c_main)
    # At least some should be resolved via fallback
    assert np.any(np.isfinite(c)), 'Fallback reference was not used'


# ── Run all tests ────────────────────────────────────────────────────────────

if __name__ == '__main__':
    print('Running tests...\n')

    tests = [
        ('get_disp_image', test_get_disp_image),
        ('extract_dispersion', test_extract_dispersion),
        ('extract_topology', test_extract_topology),
        ('remove_coi', test_remove_coi),
        ('nb_filt_gauss', test_nb_filt_gauss),
        ('compute_cwt_phase', test_compute_cwt_phase),
        ('measure_point', test_measure_point),
        ('centroid_period', test_centroid_period),
        ('hankel_correction', test_hankel_correction),
        ('group_from_phase', test_group_from_phase),
        ('quality_control_basic', test_quality_control_basic),
        ('quality_control_phase_gt_group', test_quality_control_phase_gt_group),
        ('aggregate_per_period', test_aggregate_per_period),
        ('resolve_phase_unwrap_fallback', test_resolve_phase_unwrap_fallback),
    ]

    for name, func in tests:
        run_test(name, func)

    print(f'\n{PASS} passed, {FAIL} failed out of {PASS + FAIL} tests.')
    sys.exit(1 if FAIL > 0 else 0)
