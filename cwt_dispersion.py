"""
CWT-based FTAN dispersion measurement engine.

Morlet continuous wavelet transform for group-velocity extraction,
following the method of Levshin et al. (1989, 1992) implemented via
pycwt. Includes argmax ridge tracking, topology-based multi-peak
picking (findpeaks), and narrowband Gaussian SNR estimation.

References
----------
- Levshin, A. L., et al. (1989). Seismic Surface Waves in a Laterally
  Inhomogeneous Earth. Kluwer.
- Levshin, A. L., et al. (1992). Making and validating broadband
  surface wave dispersion measurements. Ann. Geofis., 35, 17-27.
- Shapiro, N. M. & Singh, S. K. (1999). A systematic error in
  estimating surface-wave group-velocity dispersion curves and a
  procedure for its correction. BSSA, 89, 1138-1142.
"""

import numpy as np
import pycwt
import scipy
from scipy import fft, interpolate
from scipy.signal import hilbert
from findpeaks import findpeaks


# ── CWT FTAN image ──────────────────────────────────────────────────────────

def get_disp_image(ccf, dist, dt, Tmin=0.1, dT=0.1, vmin=0.2, vmax=4.0,
                   dvel=0.01):
    """
    Build the period-vs-group-velocity FTAN image using a Morlet CWT.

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

    Returns
    -------
    amp : 2-D array, shape (n_period, n_vel)
        Normalised FTAN image (each row scaled to its own maximum).
    per : 1-D array
        Period axis (s).
    vel : 1-D array
        Group-velocity axis (km/s).
    """
    # CWT parameters -- 12 sub-octaves per octave (Morlet wavelet)
    dj = 1 / 12
    s0 = -1  # smallest scale = 2*dt
    J = -1   # auto number of scales

    Tmax = dist / 3.0  # longest usable period
    fmin = 1.0 / Tmax
    fmax = 1.0 / Tmin
    per = np.arange(Tmin, Tmax, dT)
    vel = np.arange(vmin, vmax, dvel)

    # Trim data to the velocity window
    npts = ccf.shape[0]
    pt1 = max(int(dist / vmax / dt), 10)
    pt2 = min(int(dist / vmin / dt), npts)
    indx = np.arange(pt1, pt2)
    tvec = indx * dt
    data = ccf[indx]

    # Morlet CWT
    cwt, sj, freq, coi, _, _ = pycwt.cwt(data, dt, dj, s0, J, 'morlet')

    if fmax > np.max(freq) or fmax <= fmin:
        raise ValueError(
            f'Frequency out of limits: fmin={fmin:.4f}, fmax={fmax:.4f}, '
            f'max CWT freq={np.max(freq):.4f}')

    freq_ind = np.where((freq >= fmin) & (freq <= fmax))[0]
    cwt = cwt[freq_ind]
    freq = freq[freq_ind]
    period = 1.0 / freq

    # Squared amplitude (energy)
    rcwt = np.abs(cwt) ** 2

    # Interpolate onto regular period-velocity grid
    fc = scipy.interpolate.interp2d(dist / tvec, period, rcwt)
    amp = fc(vel, per)

    # Per-row normalisation
    for ii in range(len(per)):
        row_max = np.max(amp[ii])
        if row_max > 0:
            amp[ii] /= row_max

    return amp, per, vel


# ── Argmax ridge picker ─────────────────────────────────────────────────────

def extract_dispersion(amp, per, vel, dist, vmax=4.0, maxgap=3,
                       minlambda=1.0):
    """
    Track the global maximum at each period with continuity enforcement.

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
        elif dist / (per[ii] * gv[ii]) < minlambda:
            gv[ii] = 0

    # Continuity check -- require 15 consecutive smooth points
    for ii in range(1, nper - 15):
        if gv[ii] == 0:
            continue
        for jj in range(15):
            if ii + jj + 1 >= nper:
                break
            if np.abs(gv[ii + jj] - gv[ii + jj + 1]) > maxgap * dvel:
                gv[ii] = 0
                break

    good = np.where(gv > 0)[0]
    pick_per = per[good]
    pick_gv = gv[good]
    pick_score = score[good]

    # Remove isolated outliers
    keep = list(range(len(pick_per)))
    for ii in range(2, len(pick_per) - 1):
        expected = pick_gv[ii - 1] + (pick_gv[ii + 1] - pick_gv[ii - 1])
        if pick_gv[ii] > expected:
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
    pick_per, pick_vel, pick_score : lists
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

def nb_filt_gauss(ccf, dt, fn_array, dist, alpha=10, vmin=0.2, vmax=4.0):
    """
    Narrowband Gaussian filtering to measure SNR at each frequency.

    Signal window: [dist/vmax, dist/vmin].
    Noise window: same length, taken from the tail of the trace.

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

    Returns
    -------
    snr_nb : 1-D array
        Narrowband SNR (linear) at each frequency.
    snr_bb : float
        Broadband SNR (linear).
    """
    fn_array = np.atleast_1d(fn_array)
    signal_win = np.arange(int(dist / vmax / dt), int(dist / vmin / dt))
    noise_start = len(ccf) - 2 * len(signal_win)
    noise_win = np.arange(noise_start, noise_start + len(signal_win))

    # Clip windows to valid range
    signal_win = signal_win[signal_win < len(ccf)]
    noise_win = noise_win[(noise_win >= 0) & (noise_win < len(ccf))]

    noise_rms_bb = np.sqrt(np.mean(ccf[noise_win] ** 2))
    snr_bb = (np.max(np.abs(ccf[signal_win])) / noise_rms_bb
              if noise_rms_bb > 0 else 0.0)

    omgn_array = 2 * np.pi * fn_array
    Nfft = fft.next_fast_len(len(ccf))
    ccf_freq = fft.fft(ccf, n=Nfft)
    freq_samp = 2 * np.pi * np.abs(fft.fftfreq(Nfft, dt))

    snr_nb = np.zeros(len(omgn_array), dtype=np.float32)
    for i, omgn in enumerate(omgn_array):
        if omgn == 0:
            continue
        gauss = np.exp(-alpha * ((freq_samp - omgn) / omgn) ** 2)
        filtered = fft.ifft(ccf_freq * gauss, n=Nfft).real[:len(ccf)]
        envelope = np.abs(hilbert(filtered))
        noise_rms = np.sqrt(np.mean(envelope[noise_win] ** 2))
        if noise_rms > 0 and len(signal_win) > 0:
            snr_nb[i] = np.max(envelope[signal_win]) / noise_rms

    return snr_nb, snr_bb
