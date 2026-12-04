"""
CWT-based FTAN dispersion measurement engine.

Morlet continuous wavelet transform for group-velocity extraction,
following the method of Levshin et al. (1989, 1992) implemented via
pycwt. Includes argmax ridge tracking, topology-based multi-peak
picking (findpeaks), cone-of-influence filtering, and narrowband
Gaussian SNR estimation with gap-based noise window.

References
----------
- Levshin, A. L., et al. (1989). Seismic Surface Waves in a Laterally
  Inhomogeneous Earth. Kluwer.
- Levshin, A. L., et al. (1992). Making and validating broadband
  surface wave dispersion measurements. Ann. Geofis., 35, 17-27.
"""

import numpy as np
import pycwt
import scipy
import scipy.signal
from scipy import fft
from scipy.interpolate import RegularGridInterpolator
from scipy.signal import hilbert
from findpeaks import findpeaks


# ── CWT FTAN image ──────────────────────────────────────────────────────────

def get_disp_image(ccf, dist, dt, Tmin=0.1, dT=0.1, vmin=0.2, vmax=5.0,
                   dvel=0.01, vave=3.0):
    """
    Build the period-vs-group-velocity FTAN image using a Morlet CWT.

    The trace is windowed between dist/vmax and dist/vmin with a Tukey
    taper before the CWT, preventing artificial high frequencies at the
    cut edges. Interpolation uses RegularGridInterpolator.

    Parameters
    ----------
    ccf : 1-D array
        One-sided (positive-lag or symmetrised) cross-correlation.
    dist : float
        Inter-station distance (km).
    dt : float
        Sampling interval (s).
    Tmin, dT : float
        Minimum period and period step for the output grid (s).
    vmin, vmax, dvel : float
        Group-velocity axis limits and step (km/s).
    vave : float
        Average velocity for Tmax = dist/vave (km/s).

    Returns
    -------
    amp : 2-D array, shape (n_period, n_vel)
        Normalised FTAN image (each row scaled to its own maximum).
    per : 1-D array
        Period axis (s).
    vel : 1-D array
        Group-velocity axis (km/s).
    coi : 1-D array
        Cone of influence (period at each time sample, s).
    """
    ccf = np.asarray(ccf, dtype=float).copy()
    npts = len(ccf)

    # CWT parameters -- 12 sub-octaves per octave (Morlet wavelet)
    dj = 1 / 12
    s0 = -1  # smallest scale = 2*dt
    J = -1   # auto number of scales

    Tmax = dist / vave
    fmin = 1.0 / Tmax
    fmax = 1.0 / Tmin
    per = np.arange(Tmin, Tmax, dT)
    vel = np.arange(vmin, vmax, dvel)

    # ── Tukey-windowed trimming to velocity window ──────────────────────
    i_first = max(int(dist / vmax / dt), 10)
    i_last = min(int(dist / vmin / dt), npts // 2)

    window = np.zeros(npts)
    n_win = i_last - i_first
    if n_win > 0:
        window[i_first:i_last] = scipy.signal.windows.tukey(
            n_win, 0.05, sym=True)
    ccf_windowed = (ccf * window)[:i_last]
    tvec = np.arange(i_last) * dt

    # ── Morlet CWT ──────────────────────────────────────────────────────
    cwt_coeff, sj, freq, coi_raw, _, _ = pycwt.cwt(
        ccf_windowed, dt, dj, s0, J, 'morlet')

    if fmax > np.max(freq) or fmax <= fmin:
        raise ValueError(
            f'Frequency out of limits: fmin={fmin:.4f}, fmax={fmax:.4f}, '
            f'max CWT freq={np.max(freq):.4f}')

    freq_ind = np.where((freq >= fmin) & (freq <= fmax))[0]
    cwt_coeff = cwt_coeff[freq_ind, 1:]  # drop t=0 sample
    freq = freq[freq_ind]
    coi_raw = coi_raw[1:]  # drop t=0
    tvec = tvec[1:]
    period = 1.0 / freq

    # Squared amplitude (energy)
    rcwt = np.abs(cwt_coeff) ** 2

    # ── Interpolate onto regular period-velocity grid ───────────────────
    # Build velocity from time: vel_from_time = dist / tvec
    vel_from_time = dist / tvec
    # period is decreasing (freq increasing), flip for monotonic ascending
    if period[0] > period[-1]:
        period_sorted = period[::-1]
        rcwt_sorted = rcwt[::-1, :]
    else:
        period_sorted = period
        rcwt_sorted = rcwt

    # vel_from_time is decreasing (tvec increasing), flip
    if vel_from_time[0] > vel_from_time[-1]:
        vel_sorted = vel_from_time[::-1]
        rcwt_sorted = rcwt_sorted[:, ::-1]
    else:
        vel_sorted = vel_from_time
        # already ascending

    interp = RegularGridInterpolator(
        (period_sorted, vel_sorted), rcwt_sorted,
        method='linear', bounds_error=False, fill_value=0.0)

    # Build meshgrid for output
    per_grid, vel_grid = np.meshgrid(per, vel, indexing='ij')
    pts = np.column_stack([per_grid.ravel(), vel_grid.ravel()])
    amp = interp(pts).reshape(len(per), len(vel))

    # Per-row normalisation
    for ii in range(len(per)):
        row_max = np.max(amp[ii])
        if row_max > 0:
            amp[ii] /= row_max

    # COI: at each time sample, the period below which edge effects matter
    # Convert to seconds (COI from pycwt is in period units)
    coi_period = coi_raw  # pycwt returns COI as period in seconds

    return amp, per, vel, coi_period


# ── Cone of influence filtering ──────────────────────────────────────────────

def remove_coi(pick_per, pick_gv, pick_score, vel, coi, dist, dt):
    """
    Remove picks affected by CWT edge effects (cone of influence).

    A pick at period T and group velocity U arrives at time t = dist/U.
    If T > COI(t), the pick is inside the cone of influence and is dropped.

    Parameters
    ----------
    pick_per, pick_gv, pick_score : 1-D arrays
        Picked periods, velocities, scores.
    vel : 1-D array
        Velocity axis (not used directly but kept for API consistency).
    coi : 1-D array
        Cone of influence: period (s) at each time sample.
    dist : float
        Inter-station distance (km).
    dt : float
        Sampling interval (s).

    Returns
    -------
    pick_per, pick_gv, pick_score : 1-D arrays
        Filtered picks.
    """
    if len(pick_per) == 0 or len(coi) == 0:
        return pick_per, pick_gv, pick_score

    keep = []
    for i in range(len(pick_per)):
        T = pick_per[i]
        U = pick_gv[i]
        if U <= 0:
            continue
        t_arrival = dist / U
        # Sample index in the COI array (COI starts at t=dt, sample 1)
        isamp = int(t_arrival / dt) - 1
        isamp = np.clip(isamp, 0, len(coi) - 1)
        # Keep if the period is shorter than the COI at that time
        if T <= coi[isamp]:
            keep.append(i)

    if not keep:
        return np.array([]), np.array([]), np.array([])

    keep = np.array(keep)
    return pick_per[keep], pick_gv[keep], pick_score[keep]


# ── Argmax ridge picker ─────────────────────────────────────────────────────

def extract_dispersion(amp, per, vel, dist, vmax=5.0, maxgap=20,
                       minlambda=1.0, min_seg=5):
    """
    Track the global maximum at each period with continuity enforcement.

    Builds continuous segments requiring min_seg consecutive periods with
    jumps no larger than maxgap velocity bins.

    Parameters
    ----------
    amp : 2-D array (n_period, n_vel)
    per, vel : 1-D arrays
    dist : float
        Inter-station distance (km).
    vmax : float
        Upper velocity limit for edge rejection (km/s).
    maxgap : int
        Maximum allowed jump in velocity bins between adjacent periods.
    minlambda : float
        Minimum distance/wavelength ratio.
    min_seg : int
        Minimum number of consecutive periods for a valid segment.

    Returns
    -------
    pick_per, pick_gv, pick_score : 1-D arrays
        Picked periods, group velocities, and amplitude-over-median scores.
    """
    nper = amp.shape[0]
    gv = np.zeros(nper, dtype=np.float32)
    score = np.zeros(nper, dtype=np.float32)
    dvel = vel[1] - vel[0]

    for ii in range(nper):
        if per[ii] == 0:
            continue
        maxvalue = np.max(amp[ii])
        indx = np.argmax(amp[ii])
        gv[ii] = vel[indx]
        median_val = np.median(amp[ii])
        score[ii] = maxvalue / median_val if median_val > 0 else 0

        # Reject picks near velocity limits
        if np.abs(gv[ii] - vmax) < 3 * dvel:
            gv[ii] = 0
        elif np.abs(gv[ii] - vel[0]) < 3 * dvel:
            gv[ii] = 0
        # Far-field criterion
        elif gv[ii] > 0 and dist / (per[ii] * gv[ii]) < minlambda:
            gv[ii] = 0

    # Build continuous segments with min_seg enforcement
    # Walk through periods, extending segments where jumps are within maxgap
    segments = []
    seg_start = None
    for ii in range(nper):
        if gv[ii] == 0:
            # End current segment if any
            if seg_start is not None:
                segments.append((seg_start, ii))
                seg_start = None
            continue
        if seg_start is None:
            seg_start = ii
        elif np.abs(gv[ii] - gv[ii - 1]) > maxgap * dvel:
            # Jump too large: end segment, start new one
            segments.append((seg_start, ii))
            seg_start = ii
    if seg_start is not None:
        segments.append((seg_start, nper))

    # Zero out segments shorter than min_seg
    for s_start, s_end in segments:
        length = sum(1 for j in range(s_start, s_end) if gv[j] > 0)
        if length < min_seg:
            for j in range(s_start, s_end):
                gv[j] = 0

    good = np.where(gv > 0)[0]
    pick_per = per[good]
    pick_gv = gv[good]
    pick_score = score[good]

    # Remove isolated spikes: more than maxgap velocity steps from the mean
    # of both neighbours, tested only where the neighbours are adjacent
    # periods (Haute-Sorne fix of the noisepy test, which reduced to
    # gv[i] > gv[i+1]).
    dvel = vel[1] - vel[0]
    keep = list(range(len(pick_per)))
    for ii in range(2, len(pick_per) - 1):
        if (good[ii + 1] - good[ii - 1]) != 2:
            continue
        mid = 0.5 * (pick_gv[ii - 1] + pick_gv[ii + 1])
        if np.abs(pick_gv[ii] - mid) > maxgap * dvel:
            keep.remove(ii)

    return pick_per[keep], pick_gv[keep], pick_score[keep]


# ── Topology picker ──────────────────────────────────────────────────────────

def extract_curves_topology(amp, per, vel, limit=0.3):
    """
    Pick all significant peaks at each period using topological persistence.

    Parameters
    ----------
    amp : 2-D array (n_period, n_vel)
    per, vel : 1-D arrays
    limit : float
        Minimum persistence score (0-1).

    Returns
    -------
    pick_per, pick_vel, pick_score : 1-D arrays
        Periods, velocities, and persistence scores for all detected peaks.
    """
    fp = findpeaks(method='topology', verbose=0, limit=limit)
    peaks = []
    for iT in range(amp.shape[0]):
        X = amp[iT, :]
        try:
            results = fp.fit(X)
            imax = results['persistence']['y']
            scores = results['persistence']['score']
            for p, sc in zip(imax, scores):
                if p == 0 or p == amp.shape[1] - 1:
                    continue
                peaks.append((per[iT], vel[p], sc))
        except Exception:
            pass

    if not peaks:
        return np.array([]), np.array([]), np.array([])

    pick_per = np.array([t[0] for t in peaks])
    pick_vel = np.array([t[1] for t in peaks])
    pick_sco = np.array([t[2] for t in peaks])
    return pick_per, pick_vel, pick_sco


# ── Narrowband Gaussian SNR ─────────────────────────────────────────────────

def nb_filt_gauss(ccf, dt, fn_array, dist, alpha=5, vmin=0.2, vmax=5.0,
                  snr_gap_periods=2.0, snr_min_noise_s=10.0):
    """
    Narrowband Gaussian filtering to measure SNR at each frequency.

    Signal window: [dist/vmax, dist/vmin].
    Noise window: starts snr_gap_periods after the signal end, same length
    as the signal window. Returns NaN if the noise window is shorter than
    max(snr_min_noise_s, 5 * period).

    Parameters
    ----------
    ccf : 1-D array
        One-sided cross-correlation.
    dt : float
        Sampling interval (s).
    fn_array : array-like
        Centre frequencies (Hz) at which to measure SNR.
    dist : float
        Inter-station distance (km).
    alpha : float
        Gaussian bandwidth parameter.
    vmin, vmax : float
        Velocity bounds for the signal window (km/s).
    snr_gap_periods : float
        Gap between signal end and noise start (in periods).
    snr_min_noise_s : float
        Minimum noise window duration (s). SNR is NaN if less available.

    Returns
    -------
    snr_nb : 1-D array
        Narrowband SNR (linear) at each frequency. NaN where noise window
        is too short.
    snr_bb : float
        Broadband SNR (linear).
    """
    fn_array = np.atleast_1d(fn_array)
    sig_start = int(dist / vmax / dt)
    sig_end = int(dist / vmin / dt)
    signal_win = np.arange(sig_start, min(sig_end, len(ccf)))

    if len(signal_win) == 0:
        return np.full(len(fn_array), np.nan, dtype=np.float32), 0.0

    # Broadband SNR (using tail noise for broadband)
    tail_start = len(ccf) - 2 * len(signal_win)
    tail_win = np.arange(max(0, tail_start), len(ccf))
    noise_rms_bb = np.sqrt(np.mean(ccf[tail_win] ** 2)) if len(tail_win) > 0 else 0
    snr_bb = (np.max(np.abs(ccf[signal_win])) / noise_rms_bb
              if noise_rms_bb > 0 else 0.0)

    # Narrowband
    Nfft = fft.next_fast_len(len(ccf))
    spec = fft.fft(ccf, n=Nfft)
    wabs = 2 * np.pi * np.abs(fft.fftfreq(Nfft, dt))

    snr_nb = np.full(len(fn_array), np.nan, dtype=np.float32)

    for k, fn in enumerate(fn_array):
        if fn <= 0:
            continue
        wn = 2 * np.pi * fn
        T = 1.0 / fn

        # Noise window: starts snr_gap_periods after signal end
        noise_s0 = sig_end + int(np.ceil(snr_gap_periods * T / dt))
        noise_s1 = min(len(ccf), noise_s0 + len(signal_win))

        # Check minimum noise duration
        noise_dur = (noise_s1 - noise_s0) * dt
        if noise_dur < max(snr_min_noise_s, 5 * T):
            continue  # leave as NaN

        if noise_s0 >= noise_s1 or noise_s0 >= len(ccf):
            continue

        # Gaussian band-pass
        gauss = np.exp(-alpha * ((wabs - wn) / wn) ** 2)
        filtered = fft.ifft(spec * gauss, n=Nfft).real[:len(ccf)]
        envelope = np.abs(hilbert(filtered))

        noise_rms = np.sqrt(
            np.sum(envelope[noise_s0:noise_s1] ** 2) / (noise_s1 - noise_s0))
        if noise_rms > 0:
            snr_nb[k] = np.max(envelope[signal_win]) / noise_rms

    return snr_nb, snr_bb
