#!/usr/bin/env python3
"""
Unit tests for the CWT dispersion picking workflow.
Run with: python test_workflow.py
"""

import contextlib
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
    except Exception:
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


@contextlib.contextmanager
def cfg_override(**attrs):
    """Set config attributes for the duration of a block, then restore."""
    import config as cfg
    saved = {k: getattr(cfg, k) for k in attrs}
    try:
        for k, v in attrs.items():
            setattr(cfg, k, v)
        yield cfg
    finally:
        for k, v in saved.items():
            setattr(cfg, k, v)


def write_csv(path, **cols):
    import pandas as pd
    pd.DataFrame(cols).to_csv(path, index=False)
    return path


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
    assert len(nper) >= 3, f'too few picks: {nper}'
    assert np.all(np.diff(nper) > 0), 'periods not increasing'
    # the synthetic is built with vg = 1.5 km/s, centred at 0.2 s
    i = np.argmin(np.abs(nper - 0.2))
    assert abs(nper[i] - 0.2) < 1e-6 and abs(gv[i] - 1.5) <= 0.1, (nper, gv)
    band = (nper >= 0.15) & (nper <= 0.35)    # outside it: no signal energy
    assert band.sum() >= 3 and np.all(np.abs(gv[band] - 1.5) <= 0.1), gv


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
    # recovers vg = 1.5 km/s across the signal band
    band = (nper >= 0.15) & (nper <= 0.35)
    assert band.sum() >= 3, nper
    assert np.all(np.abs(gv[band] - 1.5) <= 0.1), (nper, gv)


def test_remove_coi():
    """COI filter (Haute-Sorne rule): drop picks with T > COI(U) and every
    longer period once one pick is dropped."""
    import cwt_dispersion as cwt
    vel = np.linspace(0.5, 4.0, 36)
    coi = np.full(len(vel), 3.0)
    coi[vel < 1.0] = 1.0                 # slow arrivals: short safe periods
    per = np.array([0.5, 1.0, 2.0, 2.5, 3.5, 4.0])
    gv = np.array([2.0, 2.0, 0.8, 2.0, 2.0, 2.0])
    sc = np.arange(6.0)
    # 2.0 s at 0.8 km/s is inside (COI 1.0 s); 2.5 s at 2 km/s is fine on
    # its own (COI 3.0) but longer than the first break, so it goes too
    per_f, gv_f, sc_f = cwt.remove_coi(per, gv, sc, vel, coi)
    assert list(per_f) == [0.5, 1.0], per_f
    assert list(sc_f) == [0.0, 1.0]
    # no pick inside: nothing removed
    p2, _, _ = cwt.remove_coi(per[:2], gv[:2], sc[:2], vel, coi)
    assert len(p2) == 2
    # get_disp_image returns the COI on the velocity grid
    dt = 0.01
    t = np.arange(0, 20, dt)
    ccf = np.sin(2 * np.pi * t / 1.0) * np.exp(-((t - 5.0) / 2.0) ** 2)
    amp, per_g, vel_g, coi_g = cwt.get_disp_image(ccf, 4.0, dt, Tmin=0.2,
                                                  dT=0.1, vmin=0.5, vmax=4.0)
    assert len(coi_g) == len(vel_g) and np.all(np.isfinite(coi_g))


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
    """Hankel correction slightly reduces phase velocities (about -0.26%
    at 1.1 wavelengths, falling as (d/lambda)^-2)."""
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
        assert np.all(c_corr[ok] < c[ok]), 'Hankel correction should reduce c'
    c11 = hankel_correction(np.array([2.0]), np.array([1.0]), 1.1 * 2.0)[0]
    assert abs((c11 / 2.0 - 1) * 100 + 0.26) < 0.01, c11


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


def test_export_curves():
    """Export: one median per CWT period, ff gate, bounds, vbounds rows."""
    from quality_control import export_curves
    n = 6
    p = {
        'group_velocity': np.array([1.5, 1.6, 1.5, 1.6, 4.0, 1.6]),
        'phase_velocity': np.array([2.0, 2.1, 2.0, 2.1, 9.0, 2.1]),
        'T_scale': np.array([0.2, 0.3, 0.2, 0.3, 0.2, 2.0]),
        'group_ok': np.ones(n, dtype=bool),
        'phase_ok': np.ones(n, dtype=bool),
    }
    ph, gr = export_curves(p, dist=2.0, phase_ff_min=1.5, hankel=False,
                           band_phase=(0.25, 1.0),
                           group_bounds={'upper': [[0.1, 1.55]]})
    kept = ph['dropped_by'] == ''
    assert np.allclose(ph['period'][kept], [0.2, 0.3]), ph
    # 2 km / (2.1 km/s * 2.0 s) = 0.48 wavelengths < 1.5
    assert 'phase_ff1.5' in ph['dropped_by']
    assert 'export_vbounds' in ph['dropped_by']        # c = 9.0 > 4.5
    assert list(ph['in_arm_band'][:3]) == [0, 1, 0]
    # group: 4.0 outside (0.2, 3.6); 1.6 above the k3 upper bound 1.55
    assert np.allclose(gr['period'], [0.2, 0.3, 2.0])
    assert list(gr['dropped_by']) == ['', 'k3_bound', 'k3_bound']


def test_phase_from_group_roundtrip():
    """phase_from_group inverts group_from_phase given the true anchor."""
    from phase_velocity import group_from_phase, phase_from_group
    T = np.arange(0.5, 5.0, 0.05)
    c = 1.6 + 0.35 * T - 0.02 * T ** 2      # smooth normal dispersion
    U = group_from_phase(T, c)
    T2, c2 = phase_from_group(T, U, c[-1])
    assert np.allclose(T2, T)
    assert np.nanmax(np.abs(c2 - c) / c) < 0.005, np.nanmax(np.abs(c2 - c) / c)


def test_argmax_spike_filter():
    """A one-period spike is removed; a smoothly falling curve is kept
    (the old noisepy test, gv[i] > gv[i+1], dropped every falling pick)."""
    import cwt_dispersion as cwt
    per = np.arange(0.5, 3.0, 0.1)
    vel = np.arange(0.2, 5.0, 0.01)
    curve = 2.0 - 0.2 * (per - per[0])         # falling with period
    curve[12] += 0.5                           # 50-bin spike
    amp = np.exp(-((vel[None, :] - curve[:, None]) / 0.05) ** 2)
    nper, gv, _ = cwt.extract_dispersion(amp, per, vel, dist=50.0, vmax=5.0,
                                         maxgap=20, minlambda=0.0, min_seg=3)
    assert not np.any(np.isclose(nper, per[12])), 'spike survived'
    assert len(nper) == len(per) - 1, f'kept {len(nper)} of {len(per)}'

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


def test_products_without_ftan():
    """process_pair does not crash when every FTAN image fails (products
    used to hit a NameError on the leftover per/vel grid)."""
    import os
    import tempfile
    import config as cfg
    import cwt_dispersion as cwt
    import pick_dispersion as pdp

    def boom(*a, **k):
        raise ValueError('forced FTAN failure')

    tr = make_synthetic_ccf(dist=1.5, duration=20.0)
    full = np.concatenate([tr[::-1], tr[1:]])
    saved = {k: getattr(cfg, k) for k in (
        'OUTPUT_DISP', 'OUTPUT_PHASE', 'OUTPUT_EXPORT', 'OUTPUT_FIGS',
        'OUTPUT_MERGED', 'COMPONENTS', 'DO_PRODUCTS', 'PHASE_REF_FILE')}
    orig = (pdp.read_h5, cwt.get_disp_image)
    with tempfile.TemporaryDirectory() as d:
        try:
            for k in saved:
                if k.startswith('OUTPUT_'):
                    setattr(cfg, k, os.path.join(d, k))
            cfg.COMPONENTS, cfg.DO_PRODUCTS = ['ZZ', 'ZR', 'RZ', 'RR'], True
            cfg.PHASE_REF_FILE = None
            pdp.read_h5 = lambda f, stacks, comps: (
                {'dist': 1.5, 'dt': 0.01, 'maxlag': 20.0, 'azi': 0.0,
                 'baz': 180.0}, {s: {c: full for c in comps} for s in stacks})
            cwt.get_disp_image = boom
            pdp.process_pair(os.path.join(d, 'SS.A_SS.B.h5'))
        finally:
            pdp.read_h5, cwt.get_disp_image = orig
            for k, v in saved.items():
                setattr(cfg, k, v)


def test_load_yaml_unknown_key():
    """load_yaml warns on unknown keys and accepts the slurm block."""
    import io
    import os
    import tempfile
    import contextlib
    import config as cfg
    saved = (cfg.TMIN, cfg.PHASE_STACK_TYPE, cfg.SLURM)
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, 'c.yaml')
        with open(path, 'w') as f:
            f.write('tmin: 0.3\nphase_stack_type: Allstack_robust\n'
                    'tmn: 0.5\nslurm:\n  time: "1:00:00"\n')
        out = io.StringIO()
        try:
            with contextlib.redirect_stdout(out):
                cfg.load_yaml(path)
            assert cfg.TMIN == 0.3 and cfg.PHASE_STACK_TYPE == 'Allstack_robust'
            assert cfg.SLURM == {'time': '1:00:00'}
        finally:
            cfg.TMIN, cfg.PHASE_STACK_TYPE, cfg.SLURM = saved
    log = out.getvalue()
    assert "WARNING: unknown config key 'tmn'" in log, log
    assert 'slurm' not in log.replace(path, ''), log


# ── Run all tests ────────────────────────────────────────────────────────────

def test_build_glr0():
    """G_LR0 recovers a common Rayleigh wavelet from ZZ, RR and the
    +/-90 deg ZR/RZ copies, and PWS down-weights an incoherent input."""
    from scipy.signal import hilbert
    from pick_dispersion import build_glr0
    dt, n = 0.01, 4001
    t = (np.arange(n) - n // 2) * dt
    w = sum(np.exp(-((t - s * 5.0) / 0.5) ** 2) * np.cos(2 * np.pi * 1.5 * t)
            for s in (1, -1))  # causal + acausal arrival
    sgn = np.sign(t)
    hw = np.imag(hilbert(w))
    zr = -sgn * hw   # ZR = -e*H[ZZ] on pos lag (time-reversed on neg)
    rz = sgn * hw    # RZ = +e*H[ZZ]
    g = build_glr0(w, w, zr, rz)
    win = np.abs(np.abs(t) - 5.0) < 1.0
    cc = np.corrcoef(g[win], w[win])[0, 1]
    assert cc > 0.99, cc
    assert abs(np.max(np.abs(g)) / np.max(np.abs(w)) - 1) < 0.05
    # wrong sign convention destroys the coherence
    g_bad = build_glr0(w, w, -zr, -rz)
    assert np.max(np.abs(g_bad)) < 0.2 * np.max(np.abs(g))
    # incoherent RZ (noise only) and weak independent noise on the rest:
    # PWS down-weights it against the linear mean of the aligned traces
    rng = np.random.default_rng(1)
    nz = [0.05 * rng.standard_normal(n) for _ in range(3)]
    noise = 0.5 * rng.standard_normal(n)
    g_n = build_glr0(w + nz[0], w + nz[1], zr + nz[2], noise)
    lin = (3 * w + sum(nz[:2]) + sgn * np.imag(hilbert(nz[2]))
           - sgn * np.imag(hilbert(noise))) / 4
    off = (np.abs(t) > 8) & (np.abs(t) < 18)  # no signal there
    assert np.std(g_n[off]) < 0.5 * np.std(lin[off]), (
        np.std(g_n[off]), np.std(lin[off]))
    assert np.corrcoef(g_n[win], w[win])[0, 1] > 0.8


def test_farfield_period_limits():
    """Tmax_pair = d/(ff_min*U), Tmin_pair = d/(ff_max*U) for constant c;
    the ref curve is held flat outside its band."""
    from quality_control import farfield_period_limits
    T = np.linspace(1.0, 2.0, 11)
    tmin, tmax = farfield_period_limits(10.0, T, np.full(11, 2.0),
                                        (2.0, 10.0))
    assert abs(tmax - 2.5) < 1e-3 and abs(tmin - 0.5) < 1e-3, (tmin, tmax)
    # dispersive c: dist >= 2*T*U_ref(T) at Tmax, fails just above
    from phase_velocity import group_from_phase
    T = np.linspace(0.2, 5.0, 49)
    c = 1.0 + 0.3 * T
    _, tmax = farfield_period_limits(8.0, T, c, (2.0, 10.0))
    U = np.interp(tmax, T, group_from_phase(T, c))
    assert abs(8.0 - 2.0 * tmax * U) < 0.01, (tmax, U)


def test_quality_control_farfield_per_pair():
    """The per-pick test (own U) always runs on group; with farfield_T a
    pick beyond Tmax_pair also fails 'farfield_pair' for group and phase."""
    from quality_control import quality_control
    T = np.array([1.0, 2.0, 3.0, 3.0])
    U = np.array([1.0, 1.0, 0.3, 1.0])  # slow pick at 3 s: d/(TU) = 11
    p = {'group_velocity': U, 'phase_velocity': U * 1.3,
         'snr_nbG': np.full(4, 20.0), 'ratio_d_lambda': 10.0 / (T * U),
         'T_scale': T, 'nominal_period': T, 'pick_method': np.array(['argmax'] * 4),
         'score': np.ones(4)}
    q = quality_control(dict(p), 10.0, farfield=(2.0, 12.0), vave=1.0,
                        band_edge_rungs=0)
    assert q['group_ok'][2], 'per-pick test keeps the slow pick'
    q = quality_control(dict(p), 10.0, farfield=(2.0, 12.0), vave=1.0,
                        band_edge_rungs=0, farfield_T=(0.5, 2.5))
    assert list(q['group_ok']) == [True, True, False, False], q['group_ok']
    assert list(q['phase_ok']) == [True, True, False, False], q['phase_ok']
    assert q['group_killer'][2] == 'farfield_pair' == q['phase_killer'][3]
    # a pick inside the pair window but too few own wavelengths: per-pick
    q = quality_control(dict(p), 10.0, farfield=(2.0, 12.0), vave=1.0,
                        band_edge_rungs=0, farfield_T=(0.5, 20.0))
    q2 = quality_control(dict(p, ratio_d_lambda=np.array([10., 5., 1.5, 3.3])),
                         10.0, farfield=(2.0, 12.0), vave=1.0,
                         band_edge_rungs=0, farfield_T=(0.5, 20.0))
    assert q['group_ok'][2] and not q2['group_ok'][2]
    assert q2['group_killer'][2] == 'farfield' and q2['phase_ok'][2]


def test_phase_components_group_only():
    """A component outside PHASE_COMPONENTS (c_ref=None in _phase_qc) gets
    NaN phase and phase_ok False but the same group QC verdicts."""
    from scipy.interpolate import interp1d
    import config as cfg
    import pick_dispersion as pdp
    from phase_velocity import group_from_phase
    dt, n, dist = 0.01, 8192, 8.0
    f = np.fft.rfftfreq(n, dt)
    c = 1.2 + 0.4 * np.exp(-f)
    zz = np.fft.irfft(np.exp(-((f - 1.0) / 0.6) ** 2) * np.exp(
        -1j * 2 * np.pi * f * dist / c + 1j * np.pi / 4), n)
    cref = interp1d(1 / f[1:][::-1], c[1:][::-1], bounds_error=False)
    per = np.array([0.6, 0.8, 1.0, 1.3, 1.6])
    U = group_from_phase(per, cref(per))
    picks = {'argmax': (per, U, np.ones(5), np.full(5, 50.0))}
    saved = (cfg.TMIN, cfg.VG_MIN, cfg.VG_MAX, cfg.VAVE)
    cfg.TMIN, cfg.VG_MIN, cfg.VG_MAX, cfg.VAVE = 0.3, 0.5, 4.0, 1.0
    try:
        a = pdp._phase_qc(zz, dist, dt, picks, cref)
        b = pdp._phase_qc(zz, dist, dt, picks, None)
    finally:
        cfg.TMIN, cfg.VG_MIN, cfg.VG_MAX, cfg.VAVE = saved
    assert a['phase_ok'].any() and np.allclose(
        a['phase_velocity'], cref(a['T_scale']), rtol=0.01)
    assert np.all(np.isnan(b['phase_velocity'])) and not b['phase_ok'].any()
    assert np.array_equal(a['group_ok'], b['group_ok'])
    assert np.array_equal(a['T_scale'], b['T_scale'])


# ── Pass 1: pick_dispersion.process_pair ─────────────────────────────────────

def test_process_pair_outputs():
    """process_pair on a vg = 1.5 km/s synthetic writes the three per-pair
    tables, with group picks at 1.5 km/s for every lag and picker."""
    import os
    import tempfile
    import pandas as pd
    import pick_dispersion as pdp

    tr = make_synthetic_ccf(dist=3.0, duration=20.0)
    full = np.concatenate([tr[::-1], tr[1:]])
    orig = pdp.read_h5
    with tempfile.TemporaryDirectory() as d:
        dirs = {k: os.path.join(d, k) for k in (
            'OUTPUT_DISP', 'OUTPUT_PHASE', 'OUTPUT_EXPORT', 'OUTPUT_FIGS',
            'OUTPUT_MERGED')}
        try:
            with cfg_override(COMPONENTS=['ZZ'], DO_PRODUCTS=False,
                              PHASE_REF_FILE=None, **dirs):
                pdp.read_h5 = lambda f, stacks, comps: (
                    {'dist': 3.0, 'dt': 0.01, 'maxlag': 20.0, 'azi': 0.0,
                     'baz': 180.0}, {s: {c: full for c in comps}
                                     for s in stacks})
                pdp.process_pair(os.path.join(d, 'SS.A_SS.B.h5'))
        finally:
            pdp.read_h5 = orig
        g = pd.read_csv(os.path.join(dirs['OUTPUT_DISP'],
                                     'SS.A_SS.B_group_all.csv'))
        q = pd.read_csv(os.path.join(dirs['OUTPUT_PHASE'],
                                     'SS.A_SS.B_phase.csv'))
        ex = pd.read_csv(os.path.join(dirs['OUTPUT_EXPORT'],
                                      'SS.A_SS.B_export.csv'))
    assert set(g.lag) == {'neg', 'pos', 'sym'}, set(g.lag)
    assert set(g.pick_method) == {'argmax', 'topology'}, set(g.pick_method)
    assert (g.component == 'ZZ').all() and (g.distance == 3.0).all()
    assert np.allclose(g.group_velocity, 1.5, atol=0.1), \
        g.group_velocity.describe()
    # one QC row per group pick; no reference curve -> no phase velocity
    assert len(q) == len(g)
    assert {'group_ok', 'phase_ok', 'group_killer', 'phase_killer'} <= set(q)
    assert q.phase_velocity.isna().all() and not q.phase_ok.any()
    assert {'kind', 'period', 'velocity', 'kept', 'dropped_by'} <= set(ex)


# ── step0: reference phase curve ─────────────────────────────────────────────

def test_build_reference_curve():
    """Median over pairs per period; phase_ok == 0 rows, other components
    and periods with fewer than min_pairs pairs are left out."""
    import os
    import tempfile
    from phase_velocity import build_reference_curve
    T = [1.0, 2.0, 3.0]
    with tempfile.TemporaryDirectory() as d:
        files = []
        for k, dc in enumerate((0.0, 0.2, 0.4)):
            files.append(write_csv(
                os.path.join(d, f'p{k}_phase.csv'),
                period=T + [2.0, 3.0],
                phase_velocity=[2.0 + dc, 2.5 + dc, 3.0 + dc, 9.0, 9.0],
                phase_ok=[1, 1, 1, 1, 0],
                component=['GLR0'] * 3 + ['TT', 'GLR0']))
        f = build_reference_curve(files, min_pairs=3, components=['GLR0'])
        assert np.allclose(f(np.array(T)), [2.2, 2.7, 3.2])
        assert np.isclose(float(f(1.5)), 2.45)
        assert np.isnan(f(4.0)), 'extrapolated beyond the data'
        g = build_reference_curve(files, min_pairs=4, components=['GLR0'])
        assert np.isnan(g(2.0)), 'periods with too few pairs kept'


def test_reference_from_group():
    """step0 --from-group: argmax picks with SNR >= QC_SNR_MIN of far-field
    pairs only; a dispersionless U gives c = U when ratio = 1, and c rises to
    ratio*U at the longest period otherwise."""
    import os
    import tempfile
    import pandas as pd
    import step0_phase_pass2 as s0
    T = [1.0, 2.0, 3.0, 4.0]
    with tempfile.TemporaryDirectory() as d:
        disp = os.path.join(d, 'disp')
        os.makedirs(disp)

        def pair(name, dist, U):
            write_csv(os.path.join(disp, f'{name}_group_all.csv'),
                      inst_period=T * 3,
                      group_velocity=[U] * 4 + [9.0] * 8,
                      snr_nbG=[20.0] * 8 + [1.0] * 4,
                      distance=dist, component='ZZ',
                      pick_method=['argmax'] * 4 + ['topology'] * 4
                      + ['argmax'] * 4)
        for k in range(5):
            pair(f'N.A{k}_N.B{k}', 30.0, 1.5)
        pair('N.C_N.D', 2.0, 0.3)          # near field at every period
        with open(os.path.join(disp, 'N.E_N.F_group_all.csv'), 'w') as f:
            f.write('garbage\n1,2\n')      # missing columns -> skipped
        out = os.path.join(d, 'c_ref_from_group.dat')
        with cfg_override(OUTPUT_DISP=disp, OUTPUT_ROOT=d, QC_SNR_MIN=10.0,
                          QC_FARFIELD=(3.0, 10.0)):
            s0.reference_from_group(1.0, 'ZZ', 5)
            r = pd.read_csv(out)
            assert np.allclose(r.period, T) and (r.n_pairs == 5).all()
            assert np.allclose(r.group_velocity, 1.5)
            assert np.allclose(r.phase_velocity, 1.5, atol=1e-3), r
            s0.reference_from_group(1.1, 'ZZ', 5)
            r = pd.read_csv(out)
            assert np.isclose(r.phase_velocity.iloc[-1], 1.65, atol=1e-3)
            assert np.all(np.diff(r.phase_velocity) > 0), r
            os.remove(out)
            s0.reference_from_group(1.0, 'ZZ', 6)   # too few pairs
            assert not os.path.exists(out)


# ── step1: merge per-pair tables ─────────────────────────────────────────────

def test_merge_dir():
    """merge_dir streams per-pair CSVs into one table: first file fixes the
    column order, pair/station columns are added, empty and unreadable
    files are counted and skipped, nothing is left behind on failure."""
    import os
    import tempfile
    import pandas as pd
    from step1_merge_picks import merge_dir, read_merged
    with tempfile.TemporaryDirectory() as d:
        src = os.path.join(d, 'src')
        os.makedirs(src)
        write_csv(os.path.join(src, 'N.A_N.B_phase.csv'),
                  v=[1.0, 2.0], kept=[1, 0])
        write_csv(os.path.join(src, 'N.C_N.D_phase.csv'),
                  extra=['x'], kept=[1], v=[3.0])     # reordered + extra col
        open(os.path.join(src, 'N.E_N.F_phase.csv'), 'w').close()  # empty
        write_csv(os.path.join(src, 'N.G_N.H_phase.csv'), v=[], kept=[])
        with open(os.path.join(src, 'N.I_N.J_phase.csv'), 'wb') as f:
            f.write(b'\x89PNG\xff\xfe\x00')                       # binary
        write_csv(os.path.join(src, 'odd_phase.csv'), v=[4.0], kept=[1])
        write_csv(os.path.join(src, 'N.A_N.B_export.csv'), v=[9.0], kept=[1])

        out = os.path.join(d, 'merged.csv')
        st = merge_dir(src, '_phase.csv', out)
        m = pd.read_csv(out)
        assert list(m.columns) == ['v', 'kept', 'pair', 'station1',
                                   'station2'], list(m.columns)
        assert list(m.v) == [1.0, 2.0, 3.0, 4.0]
        assert list(m.pair) == ['N.A_N.B', 'N.A_N.B', 'N.C_N.D', 'odd']
        assert list(m.station1[:3]) == ['N.A', 'N.A', 'N.C']
        assert m.station1.isna().iloc[3], 'unsplittable name -> no station'
        assert (st['found'], st['merged'], st['empty'], st['unreadable'],
                st['rows']) == (6, 3, 2, 1, 4), st
        assert st['sums'] == {'kept': 3}
        assert not os.path.exists(out + '.part')

        # row_filter: rows it drops, files it empties, files it chokes on
        st = merge_dir(src, '_phase.csv', out,
                       row_filter=lambda df: df[df.v >= 2.0],
                       extra=lambda df: df.__setitem__('tag', 1))
        m = pd.read_csv(out)
        assert list(m.v) == [2.0, 3.0, 4.0] and (m.tag == 1).all()
        st = merge_dir(src, '_phase.csv', out,
                       row_filter=lambda df: df[df.v > 3.5])
        assert st['filtered_out'] == 2 and st['merged'] == 1, st
        st = merge_dir(src, '_phase.csv', out,
                       row_filter=lambda df: df[df.nope > 0])
        assert st['unreadable'] == 4 and st['merged'] == 0, st

        # nothing to merge: no output, no temp file, old output untouched
        os.remove(out)
        st = merge_dir(os.path.join(d, 'none'), '_phase.csv', out)
        assert st['found'] == 0
        assert not os.path.exists(out) and not os.path.exists(out + '.part')

        # read_merged: chunked read with row/column selection
        merge_dir(src, '_phase.csv', out)
        r = read_merged(out, keep=lambda df: df.kept == 1, drop=('pair',),
                        chunksize=1)
        assert list(r.v) == [1.0, 3.0, 4.0] and 'pair' not in r
        assert read_merged(os.path.join(d, 'missing.csv')) is None


# ── step3: summary tables behind the figures ─────────────────────────────────

def test_step3_tables():
    """Group/phase tables and per-period statistics used by the figures."""
    import pandas as pd
    import step3_post_plots as s3
    raw = pd.DataFrame({
        'component': ['ZZ', 'all4', 'ZZ-ZR'], 'inst_period': [1.0, 1.0, 2.0],
        'group_velocity': [9.0, 1.1, 1.2], 'station1': 'N.A',
        'station2': 'N.B', 'lag': 'sym'})
    qc = pd.DataFrame({
        'component': ['ZZ', 'ZZ', 'ZZ', 'ZZ'],
        'nominal_period': [1.0, 2.0, 3.0, 3.0],
        'group_velocity': [1.5, 1.6, 9.0, 1.7],
        'group_ok': [1, 1, 0, 1], 'phase_ok': [1, 0, 1, 1],
        'lag': ['sym', 'sym', 'sym', 'pos'],
        'pick_method': ['argmax', 'topology', 'argmax', 'argmax'],
        'station1': 'N.A', 'station2': 'N.B'})

    g = s3.build_group_table(raw, qc)
    # single components come only from the QC table, products from raw
    assert sorted(g.component) == ['ZZ', 'ZZ', 'ZZ', 'ZZ-ZR', 'all4']
    zz = g[g.component == 'ZZ']
    assert (zz.source == 'qc').all() and 9.0 not in zz.group_velocity.values
    assert list(zz.inst_period) == [1.0, 2.0, 3.0]
    assert (g.stasrc == 'N.A').all() and (g.starcv == 'N.B').all()
    g = s3.build_group_table(raw, qc, use_qc=False)
    assert (g.source == 'raw').all() and len(g) == 3
    assert list(s3.build_group_table(None, None).columns) == [
        'inst_period', 'group_velocity', 'component']

    ph = s3.build_phase_table(qc)
    assert list(ph.nominal_period) == [1.0, 3.0]          # phase_ok, sym
    assert len(s3.build_phase_table(qc, method='topology')) == 0
    assert len(s3.build_phase_table(qc, lag='pos')) == 1
    assert s3.build_phase_table(None) is None

    sel = s3.filter_picks(qc, 'ZZ', lag='sym', method='argmax')
    assert list(sel.nominal_period) == [1.0, 3.0]
    assert len(s3.filter_picks(qc, 'ZZ', method='all')) == 3

    T, med, p5, p95 = s3._per_period_stats(
        [1.0, 1.0, 1.0, 2.0004, 2.0], [1.0, 2.0, 3.0, 5.0, 7.0], min_count=2)
    assert np.allclose(T, [1.0, 2.0]) and np.allclose(med, [2.0, 6.0])
    assert np.all(p5 <= med) and np.all(med <= p95)
    assert len(s3._per_period_stats([1.0] * 3 + [2.0], [1.0] * 4, 3)[0]) == 1
    assert s3._per_period_stats([1.0], [1.0], 2) is None

    x, y = s3._nan_gaps([0, 1, 2, 5, 6], [10, 11, 12, 15, 16], max_step=1.5)
    assert np.isnan(x[3]) and np.isnan(y[3]) and len(x) == 6
    assert np.array_equal(x[[0, 1, 2, 4, 5]], [0, 1, 2, 5, 6])


# ── step4: cycle-skip diagnostic ─────────────────────────────────────────────

def test_step4_helpers():
    """Cycle-skip branches, period matching and reference-file parsing."""
    import os
    import tempfile
    import step4_phase_check as s4
    r = np.array([1.0, 2.0, 1000.0])
    # N = +1: one cycle too many, slower; converges to c0 at large distance
    c = s4.branch(2.0, 1.0, r, 1)
    assert np.allclose(c, 1.0 / (0.5 + 1.0 / r))
    assert np.all(c < 2.0) and abs(c[-1] - 2.0) < 0.01
    c = s4.branch(2.0, 1.0, r, -1)
    assert np.isnan(c[0]), 'negative velocity must be NaN'
    assert c[1] > 2.0 and abs(c[-1] - 2.0) < 0.01

    avail = np.array([0.5, 1.02, 2.1])
    assert s4.nearest_period(avail, 1.0, 0.1) == 1.02
    assert s4.nearest_period(avail, 3.0, 0.1) is None
    assert s4.nearest_period(np.array([]), 1.0, 0.1) is None

    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, 'ref.txt')
        with open(p, 'w') as f:
            f.write('# T c\n2.0 1.8\n1.0, 1.5\n\n3.0 2.1\n')
        assert np.allclose(s4.read_phase_ref(p),
                           [[1.0, 2.0, 3.0], [1.5, 1.8, 2.1]])
        p = write_csv(os.path.join(d, 'ref.csv'), phase_velocity=[1.8, 1.5],
                      period=[2.0, 1.0], n_pairs=[3, 4])
        assert np.allclose(s4.read_phase_ref(p), [[1.0, 2.0], [1.5, 1.8]])
        p = os.path.join(d, 'empty.txt')
        with open(p, 'w') as f:
            f.write('# nothing\n')
        try:
            s4.read_phase_ref(p)
            raise AssertionError('empty reference accepted')
        except ValueError:
            pass

        qc = write_csv(os.path.join(d, 'qc.csv'),
                       T_scale=[1.0, 2.0, 3.0, 4.0],
                       phase_velocity=[1.5, 1.6, 1.7, np.nan],
                       distance=10.0, phase_ok=[1, 1, 0, 1],
                       component=['GLR0', 'GLR0', 'GLR0', 'GLR0'],
                       lag=['sym', 'pos', 'sym', 'sym'],
                       pick_method='argmax', group_killer='', phase_killer='')
        ex = write_csv(os.path.join(d, 'ex.csv'), kind=['phase', 'group'],
                       kept=1, component='GLR0', lag='sym',
                       period=[1.0, 1.0], velocity=[1.4, 1.2], distance=10.0)
        df = s4.load_data('picks', 'GLR0', 'sym', 'all', qc_csv=qc)
        assert list(df.period) == [1.0] and list(df.c) == [1.5]
        df = s4.load_data('export', 'GLR0', 'sym', 'all', export_csv=ex)
        assert list(df.c) == [1.4]


# ── step5: median +/- MAD filter ─────────────────────────────────────────────

MAD_V = [8.0, 9.0, 9.0, 10.0, 10.0, 10.0, 11.0, 11.0, 12.0, 30.0]


def test_mad_keep():
    """median 10, MAD 1: +/- 2 MAD keeps [8, 12]; groups are split by the
    key columns and groups below min_count are rejected."""
    import pandas as pd
    from step5_mad_filter import mad_keep
    df = pd.DataFrame({'T': 1.0, 'v': MAD_V, 'comp': 'ZZ'})
    assert list(mad_keep(df, 'T', 'v', min_count=10)) == [True] * 9 + [False]
    k = mad_keep(df, 'T', 'v', upper=0.5, lower=2.0, min_count=10)
    assert list(df.v[k]) == [8.0, 9.0, 9.0, 10.0, 10.0, 10.0]
    assert not mad_keep(df, 'T', 'v', min_count=11).any()
    # a second component at the same period is its own group
    other = pd.DataFrame({'T': 1.0, 'v': [30.0] * 10, 'comp': 'RR'})
    both = pd.concat([df, other], ignore_index=True)
    k = mad_keep(both, 'T', 'v', by=['comp'], min_count=10)
    assert k.sum() == 19 and not k[9] and k[10:].all()
    assert mad_keep(both, 'T', 'v', min_count=10).sum() < 19


def _mad_tables():
    import pandas as pd
    n = len(MAD_V)
    qc = pd.DataFrame({
        'component': 'ZZ', 'lag': 'sym', 'pick_method': 'argmax',
        'nominal_period': 1.0, 'group_velocity': MAD_V + [100.0],
        'phase_velocity': [2.0] * n + [2.0],
        'group_ok': [1] * n + [0], 'phase_ok': [1] * n + [0],
        'group_killer': [np.nan] * n + ['snr'],
        'phase_killer': [np.nan] * n + ['snr']})
    ex = pd.DataFrame({
        'kind': 'group', 'component': 'ZZ', 'lag': 'sym', 'period': 1.0,
        'velocity': MAD_V + [100.0], 'kept': [1] * n + [0],
        'dropped_by': [np.nan] * n + ['count']})
    return qc, ex


def test_mad_filter_tables():
    """filter_qc / filter_export flag only QC-passed outliers, with killer
    'mad', and leave earlier rejections and the other velocity alone."""
    from step5_mad_filter import filter_qc, filter_export
    qc, ex = _mad_tables()
    qc, st = filter_qc(qc, upper=2.0, lower=2.0, min_count=10)
    assert st == {'group': (9, 10), 'phase': (10, 10)}, st
    assert qc.group_ok[9] == 0 and qc.group_killer[9] == 'mad'
    assert qc.phase_ok[9] == 1 and qc.phase_ok.sum() == 10
    assert qc.group_ok[10] == 0 and qc.group_killer[10] == 'snr'
    assert qc.group_ok[:9].all() and qc.group_killer[:9].isna().all()
    ex, st = filter_export(ex, upper=2.0, lower=2.0, min_count=10)
    assert st == (9, 10)
    assert list(ex.kept) == [1] * 9 + [0, 0]
    assert list(ex.dropped_by[9:]) == ['mad', 'count']


def test_step5_main():
    """step5 writes the filtered tables to OUTPUT_MERGED/mad2-2 and refuses
    to write over OUTPUT_MERGED itself."""
    import os
    import tempfile
    import pandas as pd
    import step5_mad_filter as s5
    from step1_merge_picks import EXPORT_MERGED_NAME, PHASE_QC_MERGED_NAME
    qc, ex = _mad_tables()
    argv = sys.argv
    with tempfile.TemporaryDirectory() as d:
        qc.to_csv(os.path.join(d, PHASE_QC_MERGED_NAME), index=False)
        ex.to_csv(os.path.join(d, EXPORT_MERGED_NAME), index=False)
        try:
            with cfg_override(OUTPUT_MERGED=d):
                sys.argv = ['step5_mad_filter.py', '--no_plots']
                s5.main()
                out = os.path.join(d, 'mad2-2')
                q = pd.read_csv(os.path.join(out, PHASE_QC_MERGED_NAME))
                e = pd.read_csv(os.path.join(out, EXPORT_MERGED_NAME))
                sys.argv = ['step5_mad_filter.py', '--no_plots',
                            '--outdir', '.']
                try:
                    s5.main()
                    raise AssertionError('wrote over OUTPUT_MERGED')
                except SystemExit:
                    pass
        finally:
            sys.argv = argv
    assert len(q) == 10, 'rows failing both QC verdicts must be dropped'
    assert list(q.group_killer.fillna('')) == [''] * 9 + ['mad']
    assert list(e.kept) == [1] * 9 + [0, 0]


if __name__ == '__main__':
    print('Running tests...\n')

    # every test_* function, in file order (the same set pytest collects)
    tests = [(name[5:], f) for name, f in list(globals().items())
             if name.startswith('test_') and callable(f)]

    for name, func in tests:
        run_test(name, func)

    print(f'\n{PASS} passed, {FAIL} failed out of {PASS + FAIL} tests.')
    sys.exit(1 if FAIL > 0 else 0)
