"""
Phase-velocity measurement using the Bensen et al. (2007) method.

Measures the CWT phase at the group-velocity arrival, unwraps along
frequency, and resolves the 2*pi cycle ambiguity against a reference
curve. Includes Hankel finite-distance correction.

The core equation (Bensen et al. 2007, GJI 169, eqs. 9-11):

    1/c = 1/U + (-phi + pi/4 + 2*pi*N) / (omega * distance)

where phi is the measured phase at the group arrival, pi/4 is the
far-field Hankel term, and N is the unknown integer cycle count.

References
----------
- Bensen, G. D., et al. (2007). Processing seismic ambient noise data
  to obtain reliable broad-band surface wave dispersion measurements.
  GJI, 169, 1239-1260.
- Shapiro, N. M. & Singh, S. K. (1999). A systematic error in
  estimating surface-wave group-velocity dispersion curves and a
  procedure for its correction. BSSA, 89, 1138-1142.
"""

import warnings
import numpy as np
import pycwt
import scipy.fft
import scipy.signal
import scipy.special


# ── CWT with phase preservation ─────────────────────────────────────────────

def compute_cwt(ccf, dist, dt, Tmin=0.1, vmin=0.2, vmax=4.0, vave=3.0):
    """
    Morlet CWT of the cross-correlation, keeping complex values for phase.

    The trace is windowed between dist/vmax and dist/vmin with a Tukey
    taper before the transform. Returns a dict with everything needed for
    phase measurement.

    Parameters
    ----------
    ccf : 1-D array
        One-sided cross-correlation starting at lag 0.
    dist : float
        Inter-station distance (km).
    dt : float
        Sampling interval (s).
    Tmin : float
        Shortest period (s).
    vmin, vmax : float
        Velocity bounds for the time window (km/s).
    vave : float
        Average velocity used to set Tmax = dist/vave (km/s).

    Returns
    -------
    d : dict
        Keys: cwt, freq, scales, tvec, dt, spectrum, omega, f0.
    """
    ccf = np.asarray(ccf, dtype=float).copy()
    npts = len(ccf)

    # Time window where surface waves arrive
    i_first = max(int(dist / vmax / dt), 10)
    i_last = min(int(dist / vmin / dt), npts // 2)

    window = np.zeros(npts)
    window[i_first:i_last] = scipy.signal.windows.tukey(
        i_last - i_first, 0.05, sym=True)
    ccf = (ccf * window)[:i_last]
    tvec = np.arange(i_last) * dt

    # Morlet CWT -- 12 sub-octaves per octave
    cwt, scales, freq, coi, _, _ = pycwt.cwt(ccf, dt, 1/12, -1, -1, 'morlet')

    fmin = vave / dist
    fmax = 1.0 / Tmin
    if fmax > np.max(freq) or fmax <= fmin:
        raise ValueError(
            f'Period range outside CWT: fmin={fmin:.4f}, fmax={fmax:.4f}')

    keep = (freq >= fmin) & (freq <= fmax)

    # Fourier spectrum for centroid period calculation
    spectrum = scipy.fft.fft(ccf)
    omega = 2 * np.pi * scipy.fft.fftfreq(len(ccf), dt)

    return {
        'cwt': cwt[keep, 1:],  # drop t=0 sample
        'freq': freq[keep],
        'scales': scales[keep],
        'tvec': tvec[1:],
        'dt': dt,
        'spectrum': spectrum,
        'omega': omega,
        'f0': 6.0,  # Morlet centre frequency
    }


# ── Phase and arrival measurement at one pick ───────────────────────────────

def measure_point(d, period, U, dist, half=8):
    """
    Measure the CWT phase at the group arrival for one pick.

    Finds the envelope maximum near dist/U, refines with a parabola,
    and reads the phase there. Also returns the instantaneous period.

    Parameters
    ----------
    d : dict
        Output of compute_cwt.
    period : float
        Nominal period of the pick (s).
    U : float
        Group velocity (km/s).
    dist : float
        Inter-station distance (km).
    half : int
        Search half-width in samples around dist/U.

    Returns
    -------
    dict with keys: U (refined), phase (rad, in [-pi, pi]),
    T_inst (s), scale_j (CWT row index), f_scale (Hz).
    """
    j = int(np.argmin(np.abs(d['freq'] - 1.0 / period)))
    row = d['cwt'][j, :]
    tvec, dt = d['tvec'], d['dt']
    env = np.abs(row)
    ph = np.unwrap(np.angle(row))

    it0 = int(np.argmin(np.abs(tvec - dist / U)))
    lo = max(1, it0 - half)
    hi = min(len(row) - 1, it0 + half + 1)
    itp = lo + int(np.argmax(env[lo:hi]))

    if itp <= 0 or itp >= len(row) - 1:
        return {'U': np.nan, 'phase': np.nan, 'T_inst': np.nan,
                'scale_j': -1, 'f_scale': np.nan}

    # Parabolic refinement
    y0, y1, y2 = env[itp - 1], env[itp], env[itp + 1]
    den = y0 - 2 * y1 + y2
    frac = float(np.clip(0.5 * (y0 - y2) / den if den != 0 else 0.0,
                         -0.5, 0.5))
    t_peak = tvec[itp] + frac * dt

    phase = float((np.interp(t_peak, tvec, ph) + np.pi) % (2 * np.pi) - np.pi)
    w_inst = (ph[itp + 1] - ph[itp - 1]) / (2.0 * dt)

    return {
        'U': float(dist / t_peak),
        'phase': phase,
        'T_inst': float(2 * np.pi / w_inst) if w_inst > 0 else np.nan,
        'scale_j': j,
        'f_scale': float(d['freq'][j]),
    }


# ── Centroid period (Shapiro & Singh 1999) ──────────────────────────────────

def centroid_period(d, period):
    """
    Energy-weighted mean frequency correction for the CWT filter.

    When the signal spectrum is not flat across the Morlet passband,
    the actual energy centre is shifted from the nominal filter frequency.

    Parameters
    ----------
    d : dict
        Output of compute_cwt.
    period : float
        Nominal period (s).

    Returns
    -------
    float
        Centroid period (s), or NaN.
    """
    j = int(np.argmin(np.abs(d['freq'] - 1.0 / period)))
    pos = d['omega'] > 0
    w = d['omega'][pos]
    filt = np.exp(-((d['scales'][j] * w - d['f0']) ** 2))
    power = np.abs(d['spectrum'][pos]) ** 2

    den_real = np.sum(filt * power)
    den_flat = np.sum(filt)
    if den_real <= 0 or den_flat <= 0:
        return np.nan

    w_real = np.sum(w * filt * power) / den_real
    w_flat = np.sum(w * filt) / den_flat
    return period * (w_flat / w_real) if w_real > 0 else np.nan


# ── Phase unwrapping and cycle-count resolution ────────────────────────────

def resolve_phase_unwrap(T, phi, U, dist, c_ref, phase_shift=np.pi/4,
                         n_search=8, seg_gap=2.5, packet_periods=1.0):
    """
    Phase velocity at every period with the 2*pi cycle count resolved.

    The wavenumber-distance product:
        k*r = omega * dist / U - phi + pi/4  (+ 2*pi * N)

    is unwrapped along frequency using group slowness as predictor,
    then one integer N per continuous segment is chosen by minimising
    the misfit to c_ref.

    Parameters
    ----------
    T : array
        Periods (s).
    phi : array
        Measured phase at group arrival (rad).
    U : array
        Group velocity (km/s).
    dist : float
        Inter-station distance (km).
    c_ref : callable or object with .fallback attribute
        Reference c_ref(period) -> km/s, returns NaN outside its band.
        If c_ref has a ``fallback`` attribute (a second callable), that
        reference is tried for segments where the main one has no coverage.
    phase_shift : float
        Far-field phase term (rad), pi/4 for Rayleigh waves.
    n_search : int
        Search range for the integer: [-n_search, +n_search].
    seg_gap : float
        Period step (x median) that starts a new segment.
    packet_periods : float
        Arrival-time jump (in periods) that starts a new segment.

    Returns
    -------
    c : array
        Phase velocity (km/s), NaN where unresolved.
    N : array of int
        Total cycle integer used at each period.
    """
    T, phi, U = (np.asarray(x, dtype=float) for x in (T, phi, U))
    out_c = np.full(len(T), np.nan)
    out_N = np.zeros(len(T), dtype=int)

    ok = np.isfinite(T) & np.isfinite(phi) & np.isfinite(U) & (T > 0) & (U > 0)
    if ok.sum() < 2:
        return out_c, out_N

    idx = np.where(ok)[0]
    w = 2.0 * np.pi / T[idx]
    o = np.argsort(w)
    idx, w = idx[o], w[o]
    Ui, phii = U[idx], phi[idx]

    # Raw k*r
    kr_raw = w * dist / Ui + (-phii + phase_shift)
    Ti = 2.0 * np.pi / w
    cref = np.array([float(c_ref(t)) for t in Ti])

    # Split into continuous segments
    dTmed = np.median(np.abs(np.diff(Ti))) if len(Ti) > 1 else 0.0
    brk = np.zeros(len(idx), dtype=bool)
    for i in range(1, len(idx)):
        packet = dist * abs(1.0/Ui[i] - 1.0/Ui[i-1]) > (
            packet_periods * 0.5 * (Ti[i] + Ti[i-1]))
        if packet or (dTmed > 0 and np.abs(Ti[i] - Ti[i-1]) > seg_gap * dTmed):
            brk[i] = True
    seg = np.cumsum(brk)

    steps = np.zeros(len(idx), dtype=int)
    kr = kr_raw.copy()
    c_out = np.full(len(idx), np.nan)
    N_out = np.zeros(len(idx), dtype=int)

    # Build list of references: main first, then fallback if available
    refs_global = [cref]
    fb = getattr(c_ref, 'fallback', None)
    if fb is not None:
        refs_global.append(np.array([float(fb(t)) for t in Ti]))

    for g in range(seg.max() + 1):
        ii = np.where(seg == g)[0]

        # Unwrap within segment using group-slowness predictor
        for j in ii[1:]:
            pred = kr[j-1] + dist * (w[j] - w[j-1]) * 0.5 * (
                1.0/Ui[j] + 1.0/Ui[j-1])
            steps[j] = int(np.round((pred - kr_raw[j]) / (2.0 * np.pi)))
            kr[j] = kr_raw[j] + 2.0 * np.pi * steps[j]

        # Choose one integer M for the whole segment
        # Try main reference first; fallback only if main gave no answer
        best_M, best = None, np.inf
        for ref_arr in refs_global:
            if best_M is not None:
                break  # main reference already decided
            for M in range(-n_search, n_search + 1):
                den = kr[ii] + 2.0 * np.pi * M
                with np.errstate(divide='ignore', invalid='ignore'), \
                     warnings.catch_warnings():
                    warnings.simplefilter('ignore', RuntimeWarning)
                    c = np.where(den > 0, w[ii] * dist / den, np.nan)
                    cost = np.nanmedian(np.abs(c - ref_arr[ii]) / ref_arr[ii])
                if np.isfinite(cost) and cost < best:
                    best, best_M = cost, M

        if best_M is None:
            continue

        den = kr[ii] + 2.0 * np.pi * best_M
        with np.errstate(divide='ignore', invalid='ignore'):
            c_out[ii] = np.where(den > 0, w[ii] * dist / den, np.nan)
        N_out[ii] = steps[ii] + best_M

    out_c[idx], out_N[idx] = c_out, N_out
    return out_c, out_N


# ── Group velocity from phase curve ─────────────────────────────────────────

def group_from_phase(T, c):
    """
    Predict group velocity from c(T) using Bensen et al. (2007) eq. 7:
        1/U = 1/c + omega * d(1/c)/d(omega)

    Parameters
    ----------
    T : array
        Periods (s).
    c : array
        Phase velocity (km/s).

    Returns
    -------
    U : array
        Predicted group velocity (km/s).
    """
    T, c = np.asarray(T, dtype=float), np.asarray(c, dtype=float)
    out = np.full(len(T), np.nan)
    g = np.isfinite(T) & np.isfinite(c) & (T > 0) & (c > 0)
    if g.sum() < 3:
        return out
    idx = np.where(g)[0]
    o = idx[np.argsort(T[idx])[::-1]]  # sort by decreasing period
    w = 2.0 * np.pi / T[o]
    sc = 1.0 / c[o]
    su = sc + w * np.gradient(sc, w)
    with np.errstate(divide='ignore', invalid='ignore'):
        out[o] = np.where(su > 0, 1.0 / su, np.nan)
    return out


# ── Hankel finite-distance correction ───────────────────────────────────────

def phase_from_group(T, U, c_anchor):
    """
    Phase velocity c(T) from a group-velocity curve U(T) by integrating
    the group slowness (inverse of :func:`group_from_phase`):
        k(omega) = k(omega0) + integral_{omega0}^{omega} d(omega') / U
    anchored at the longest period, where c = c_anchor (k0 = omega0/c_anchor).

    An anchor error shifts k by a constant at every period, which is
    exactly how a 2*pi cycle error looks (2*pi/r in k), so as a cycle
    reference the curve is valid for paths r < pi / |dk0|.

    Parameters
    ----------
    T, U : array
        Periods (s) and group velocity (km/s); NaNs are dropped.
    c_anchor : float
        Phase velocity (km/s) assumed at the longest period.

    Returns
    -------
    T_out, c_out : arrays sorted by increasing period.
    """
    T, U = np.asarray(T, dtype=float), np.asarray(U, dtype=float)
    g = np.isfinite(T) & np.isfinite(U) & (T > 0) & (U > 0)
    T, U = T[g], U[g]
    o = np.argsort(T)[::-1]                # longest period first
    T, U = T[o], U[o]
    w = 2.0 * np.pi / T                    # increasing omega
    k = w[0] / c_anchor + np.concatenate(
        [[0.0], np.cumsum(0.5 * (1.0 / U[1:] + 1.0 / U[:-1]) * np.diff(w))])
    c = w / k
    return T[::-1], c[::-1]


def hankel_correction(c, T, dist, n_iter=4):
    """
    Correct the far-field pi/4 approximation for finite kr.

    The exact H_0^(2)(kr) has a slightly different phase than the
    far-field form sqrt(2/(pi*kr)) * exp(-i(kr - pi/4)). This correction
    lowers c by about 0.26% at 1.1 wavelengths and falls as (d/lambda)^-2.

    Uses fixed-point iteration: kr <- kr_est - dphi(kr).

    Parameters
    ----------
    c : array
        Uncorrected phase velocities (km/s).
    T : array
        Periods (s).
    dist : float
        Inter-station distance (km).
    n_iter : int
        Number of fixed-point iterations.

    Returns
    -------
    c_corr : array
        Corrected phase velocities (km/s).
    """
    c, T = np.asarray(c, dtype=float), np.asarray(T, dtype=float)
    out = np.full(c.shape, np.nan)
    ok = np.isfinite(c) & np.isfinite(T) & (c > 0) & (T > 0)
    if not ok.any():
        return out

    kr_est = 2.0 * np.pi * dist / (c[ok] * T[ok])

    def dphi(kr):
        exact = scipy.special.hankel2(0, kr)
        far = np.sqrt(2.0 / (np.pi * kr)) * np.exp(-1j * (kr - np.pi/4.0))
        return np.angle(far * np.conj(exact))

    kr = kr_est.copy()
    for _ in range(n_iter):
        kr = kr_est - dphi(kr)
    out[ok] = c[ok] * kr_est / kr
    return out


# ── Measure phase velocity for a set of group-velocity picks ────────────────

def phase_for_picks(d, pick_per, pick_gv, dist, c_ref,
                    phase_shift=np.pi/4):
    """
    Run the full phase measurement pipeline for one set of picks.

    For each group-velocity pick: measure phase at the CWT group arrival,
    compute centroid period, then unwrap and resolve the cycle count.

    Parameters
    ----------
    d : dict
        Output of compute_cwt.
    pick_per : array
        Nominal periods of group picks (s).
    pick_gv : array
        Group velocities (km/s).
    dist : float
        Inter-station distance (km).
    c_ref : callable or None
        Reference phase velocity c_ref(period) -> km/s.
    phase_shift : float
        Far-field phase term (rad).

    Returns
    -------
    dict with arrays aligned to picks: T_centroid, T_inst, T_scale,
    phase, U_refined, phase_velocity, N_ambiguity, U_from_phase.
    """
    n = len(pick_per)
    r = {k: np.full(n, np.nan) for k in (
        'T_centroid', 'T_inst', 'T_scale', 'phase',
        'U_refined', 'phase_velocity', 'U_from_phase')}
    r['scale_j'] = np.full(n, -1, dtype=int)
    r['N_ambiguity'] = np.zeros(n, dtype=int)

    for i in range(n):
        T, U = float(pick_per[i]), float(pick_gv[i])
        if T <= 0 or U <= 0:
            continue
        r['T_centroid'][i] = centroid_period(d, T)
        m = measure_point(d, T, U, dist)
        r['T_inst'][i] = m['T_inst']
        r['phase'][i] = m['phase']
        r['U_refined'][i] = m['U']
        r['T_scale'][i] = 1.0/m['f_scale'] if m['f_scale'] > 0 else np.nan
        r['scale_j'][i] = m['scale_j']

    T_om = r['T_scale']
    valid = (np.isfinite(r['phase']) & np.isfinite(T_om) &
             (T_om > 0) & (r['scale_j'] >= 0))
    idx = np.where(valid)[0]

    if c_ref is not None and len(idx):
        uj, first = np.unique(r['scale_j'][idx], return_index=True)
        rep = idx[first]
        c, N = resolve_phase_unwrap(
            T_om[rep], r['phase'][rep], r['U_refined'][rep], dist, c_ref,
            phase_shift=phase_shift)
        by = {int(j): (c[k], int(N[k])) for k, j in enumerate(uj)}
        for i in idx:
            r['phase_velocity'][i], r['N_ambiguity'][i] = by[
                int(r['scale_j'][i])]

    r['U_from_phase'] = group_from_phase(T_om, r['phase_velocity'])
    return r


# ── Reference curve builder ─────────────────────────────────────────────────

def build_reference_curve(phase_files, min_pairs=3, components=None):
    """
    Build a median reference phase-velocity curve from per-pair results.

    Parameters
    ----------
    phase_files : list of str
        Paths to CSV files with columns: period, phase_velocity.
    min_pairs : int
        Minimum number of pairs at a period to include it.
    components : iterable or None
        Keep only rows whose 'component' is listed (step0 passes
        PHASE_COMPONENTS, e.g. ['GLR0'], so Love TT cannot bias the
        Rayleigh reference). None keeps all rows (also when the CSV has no
        component column).

    Returns
    -------
    callable
        Interpolator c_ref(period) -> km/s, NaN outside the band.
    """
    import pandas as pd
    from scipy.interpolate import interp1d

    all_T, all_c = [], []
    for f in phase_files:
        try:
            df = pd.read_csv(f)
            ok = np.isfinite(df['phase_velocity']) & (df['phase_velocity'] > 0)
            if 'phase_ok' in df.columns:
                ok &= df['phase_ok'].astype(bool)
            if components is not None and 'component' in df.columns:
                ok &= df['component'].isin(list(components))
            all_T.extend(df.loc[ok, 'period'].values)
            all_c.extend(df.loc[ok, 'phase_velocity'].values)
        except Exception:
            continue

    if len(all_T) == 0:
        return lambda t: np.nan

    all_T, all_c = np.array(all_T), np.array(all_c)
    periods = np.unique(np.round(all_T, 2))

    med_T, med_c = [], []
    for p in periods:
        mask = np.abs(all_T - p) < 0.05
        if mask.sum() >= min_pairs:
            med_T.append(p)
            med_c.append(np.median(all_c[mask]))

    if len(med_T) < 2:
        return lambda t: np.nan

    med_T, med_c = np.array(med_T), np.array(med_c)
    f = interp1d(med_T, med_c, bounds_error=False, fill_value=np.nan)
    return f
