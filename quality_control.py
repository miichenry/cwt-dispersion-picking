"""
Quality control gates and export aggregation for the CWT dispersion workflow.

Implements the full QC pipeline from the Haute-Sorne production workflow:
SNR, velocity bounds, far-field, band-edge, c > U, scale deduplication,
phase-jump, and phase-ridge gates. Also provides export aggregation
(one median value per CWT period).
"""

import warnings
import numpy as np


# ── Main QC function ─────────────────────────────────────────────────────────

def quality_control(p, dist,
                    snr_min=5.0,
                    qc_vbounds=(0.2, 5.0),
                    farfield=(3.0, 10.0),
                    band_edge_rungs=1,
                    vave=3.0,
                    phase_jump=0.0,
                    phase_ridge=False,
                    packet_periods=1.0):
    """
    Flag each pick: group_ok / phase_ok and the first gate that failed.

    Parameters
    ----------
    p : dict
        Pick table from the pipeline. Must contain at least:
        group_velocity, phase_velocity, snr_nbG, ratio_d_lambda,
        pick_method, nominal_period, score, T_scale, scale_j.
    dist : float
        Inter-station distance (km).
    snr_min : float
        Minimum narrowband SNR (linear).
    qc_vbounds : tuple (lo, hi)
        Velocity bounds (km/s).
    farfield : tuple (min_wl, max_wl)
        Distance/wavelength range for group picks.
    band_edge_rungs : int
        Number of CWT rungs from Tmax to reject.
    vave : float
        Average velocity for Tmax = dist/vave (km/s).
    phase_jump : float
        Max fractional rise of c between CWT periods (0 = off).
    phase_ridge : bool
        Drop phase pieces on wrong 2pi crest (False = off).
    packet_periods : float
        Arrival-time jump (in periods) that separates packets.

    Returns
    -------
    p : dict
        Input dict with group_ok, phase_ok, group_killer, phase_killer added.
    """
    U = np.asarray(p['group_velocity'], dtype=float)
    c = np.asarray(p['phase_velocity'], dtype=float)
    n = len(U)

    g_ok = np.isfinite(U) & (U > 0)
    p_ok = np.isfinite(c) & (c > 0)
    g_kill = np.array([''] * n, dtype=object)
    p_kill = np.array([''] * n, dtype=object)

    def gate(name, fail, measures=('group', 'phase')):
        nonlocal g_ok, p_ok
        if 'group' in measures:
            hit = fail & g_ok
            g_kill[hit] = name
            g_ok = g_ok & ~fail
        if 'phase' in measures:
            hit = fail & p_ok
            p_kill[hit] = name
            p_ok = p_ok & ~fail

    lo, hi = qc_vbounds
    snr = np.asarray(p['snr_nbG'], dtype=float)
    r = np.asarray(p['ratio_d_lambda'], dtype=float)

    with np.errstate(invalid='ignore'):
        # SNR gate
        gate('snr', ~(snr >= snr_min))

        # Velocity bounds
        gate('vbounds', ~((U >= lo) & (U <= hi)), ('group',))
        gate('vbounds', ~((c >= lo) & (c <= hi)), ('phase',))

        # Far-field (group only): distance/wavelength in [farfield[0], farfield[1]]
        gate('farfield',
             ~(r >= farfield[0]) | (r > farfield[1]),
             ('group',))

        # Band edge: reject periods within band_edge_rungs CWT scales of Tmax
        if 'T_scale' in p:
            T_scale = np.asarray(p['T_scale'], dtype=float)
            rung = 2.0 ** (1.0 / 12.0)  # CWT scale ratio
            Tmax_pair = dist / vave
            gate('band_edge',
                 np.isfinite(T_scale) &
                 (T_scale * rung ** band_edge_rungs > Tmax_pair))

        # Phase must be faster than group
        gate('phase_phys', ~(c > U), ('phase',))

    # Scale deduplication: one phase value per CWT scale
    if 'scale_j' in p:
        scale_j = np.asarray(p['scale_j'], dtype=int)
        pick_method = np.asarray(p['pick_method'])
        nom_per = np.asarray(p['nominal_period'], dtype=float)
        sc = np.asarray(p['score'], dtype=float)
        T_scale = np.asarray(p.get('T_scale', np.full(n, np.nan)), dtype=float)

        cand = np.where(p_ok & (scale_j >= 0))[0]
        if len(cand):
            # Rank: argmax first, then closest nominal period to T_scale,
            # then highest score
            rank = (pick_method[cand] != 'argmax').astype(int)
            dT = np.abs(nom_per[cand] - T_scale[cand])
            order = cand[np.lexsort((-sc[cand], dT, rank))]
            seen = set()
            for i in order:
                j = int(scale_j[i])
                if j in seen:
                    p_ok[i] = False
                    p_kill[i] = 'scale_dedupe'
                seen.add(j)

    # Phase jump gate (optional): where c rises by more than phase_jump
    if phase_jump > 0 and 'T_scale' in p:
        T_scale = np.asarray(p['T_scale'], dtype=float)
        idx = np.where(p_ok & np.isfinite(T_scale))[0]
        idx = idx[np.argsort(T_scale[idx], kind='stable')]
        if len(idx) > 1:
            cc = c[idx]
            brk = np.abs(np.diff(cc)) / np.minimum(cc[1:], cc[:-1]) > phase_jump
            up = (cc[1:] - cc[:-1]) / cc[:-1] > phase_jump
            seg = np.cumsum(np.r_[True, brk])
            bad = np.isin(seg, np.unique(seg[:-1][up]))
            p_kill[idx[bad]] = 'phase_jump'
            p_ok[idx[bad]] = False

    # Phase ridge gate (optional): drop pieces on wrong 2pi crest
    if phase_ridge and 'T_scale' in p:
        T_scale = np.asarray(p['T_scale'], dtype=float)
        idx = np.where(p_ok & np.isfinite(T_scale))[0]
        idx = idx[np.argsort(T_scale[idx], kind='stable')]
        if len(idx) > 1:
            keep = _ridge_keep(
                T_scale[idx], U[idx], c[idx], dist, packet_periods)
            p_kill[idx[~keep]] = 'phase_ridge'
            p_ok[idx[~keep]] = False

    p.update(
        group_ok=g_ok, phase_ok=p_ok,
        group_killer=g_kill, phase_killer=p_kill)
    return p


# ── Ridge keep (crest-jump filter) ──────────────────────────────────────────

def _ridge_keep(T, U, c, dist, n_periods):
    """
    Keep-mask that removes phase pieces sitting on another 2pi crest.

    Splits where group arrival time jumps by more than n_periods periods.
    Starting from the largest piece, keeps neighbours only if c steps by
    less than half the local crest spacing c^2 T / dist.

    Parameters
    ----------
    T : array
        CWT periods (s), increasing.
    U : array
        Group velocity (km/s).
    c : array
        Phase velocity (km/s).
    dist : float
        Inter-station distance (km).
    n_periods : float
        Arrival-time jump threshold (in periods).

    Returns
    -------
    keep : bool array
    """
    brk = dist * np.abs(np.diff(1.0 / U)) > n_periods * 0.5 * (T[1:] + T[:-1])
    seg = np.cumsum(np.r_[True, brk])
    ids = np.unique(seg)
    size = {i: int((seg == i).sum()) for i in ids}
    anchor = max(ids, key=lambda i: (size[i], i))
    keep = {anchor}

    for step in (-1, 1):
        last, i = anchor, anchor + step
        while i in size:
            a = np.where(seg == (i if step < 0 else last))[0][-1]
            b = np.where(seg == (last if step < 0 else i))[0][0]
            spacing = (0.5 * (c[a] + c[b])) ** 2 * 0.5 * (T[a] + T[b]) / dist
            if abs(c[b] - c[a]) <= 0.5 * spacing:
                keep.add(i)
                last = i
            i += step

    return np.isin(seg, list(keep))


# ── Export aggregation ───────────────────────────────────────────────────────

def aggregate_per_period(p, dist, max_std=0.2):
    """
    Export one value per CWT period (median of surviving picks).

    Parameters
    ----------
    p : dict
        Pick table after quality_control() has been applied.
    dist : float
        Inter-station distance (km).
    max_std : float
        Flag periods where std > max_std as disagreement.

    Returns
    -------
    group : dict
        Keys: T_scale, group_velocity, group_std, group_count, flagged.
    phase : dict
        Keys: T_scale, phase_velocity, phase_std, phase_count, flagged.
    """
    T_scale = np.asarray(p.get('T_scale', []), dtype=float)
    U = np.asarray(p['group_velocity'], dtype=float)
    c = np.asarray(p['phase_velocity'], dtype=float)
    g_ok = np.asarray(p['group_ok'])
    p_ok = np.asarray(p['phase_ok'])

    group = _agg(T_scale, U, g_ok, max_std)
    phase = _agg(T_scale, c, p_ok, max_std)

    return group, phase


def _agg(T_scale, values, ok_mask, max_std):
    """Aggregate values to one median per unique CWT period."""
    idx = np.where(ok_mask & np.isfinite(T_scale) & np.isfinite(values))[0]
    if len(idx) == 0:
        return {'T_scale': np.array([]), 'velocity': np.array([]),
                'std': np.array([]), 'count': np.array([]),
                'flagged': np.array([], dtype=bool)}

    # Round periods to 4 decimals for grouping
    T_rounded = np.round(T_scale[idx], 4)
    unique_T = np.unique(T_rounded)

    out_T = []
    out_v = []
    out_std = []
    out_count = []
    out_flag = []

    for t in unique_T:
        mask = T_rounded == t
        vals = values[idx[mask]]
        med = np.median(vals)
        std = np.std(vals)
        out_T.append(t)
        out_v.append(med)
        out_std.append(std)
        out_count.append(len(vals))
        out_flag.append(std > max_std)

    return {
        'T_scale': np.array(out_T),
        'velocity': np.array(out_v),
        'std': np.array(out_std),
        'count': np.array(out_count),
        'flagged': np.array(out_flag),
    }
