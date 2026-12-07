"""
Quality control gates and export aggregation for the CWT dispersion workflow.

Implements the full QC pipeline from the Haute-Sorne production workflow:
SNR, velocity bounds, far-field, band-edge, c > U, scale deduplication,
phase-jump, and phase-ridge gates. Also provides export aggregation
(one median value per CWT period).
"""

import numpy as np


# ── Median +/- MAD filter across pairs (post-processing) ─────────────────────

def mad_keep(df, per_col, v_col, by=(), upper=2.0, lower=2.0, min_count=10):
    """Boolean Series: rows whose v_col is within [median - lower*MAD,
    median + upper*MAD] of the rows sharing the same `by` columns and
    per_col value (MAD unscaled). Groups with fewer than min_count rows are
    rejected: their median and MAD are not meaningful (one pick has MAD 0
    and would always pass)."""
    keys = [df[c] for c in by] + [df[per_col]]
    v = df[v_col]
    g = v.groupby(keys, dropna=False)
    med = g.transform('median')
    mad = (v - med).abs().groupby(keys, dropna=False).transform('median')
    return ((g.transform('size') >= min_count)
            & (v <= med + upper * mad) & (v >= med - lower * mad))


# ── Main QC function ─────────────────────────────────────────────────────────

def quality_control(p, dist,
                    snr_min=5.0,
                    qc_vbounds=(0.2, 5.0),
                    farfield=(3.0, 10.0),
                    band_edge_rungs=1,
                    vave=3.0,
                    phase_jump=0.0,
                    phase_ridge=False,
                    packet_periods=1.0,
                    farfield_T=None):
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
        Distance/wavelength range for group picks (per-pick test
        dist/(T*U_pick), always applied; killer 'farfield').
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
    farfield_T : tuple (Tmin_pair, Tmax_pair) or None
        Per-pair far-field period window (see farfield_period_limits).
        When given, it is applied after the per-pick test, to group AND
        phase: picks whose nominal period (T_scale if absent) lies outside
        it fail 'farfield_pair', whatever their own velocity.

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

        # Far-field per pick (group only, as Haute-Sorne): distance/
        # wavelength in [farfield[0], farfield[1]] with each pick's own U
        gate('farfield',
             ~(r >= farfield[0]) | (r > farfield[1]),
             ('group',))

        if farfield_T is not None:
            # Far-field per pair, on top: the same period window for every
            # pick, group and phase (period = nominal_period, the one
            # ratio_d_lambda uses)
            Tp = np.asarray(p['nominal_period'] if 'nominal_period' in p
                            else p['T_scale'], dtype=float)
            gate('farfield_pair',
                 ~((Tp >= farfield_T[0]) & (Tp <= farfield_T[1])))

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


# ── Far-field period window per pair ────────────────────────────────────────

def farfield_period_limits(dist, T_ref, c_ref, farfield):
    """
    Per-pair far-field period window from a reference phase curve.

    U_ref(T) = group_from_phase(T, c_ref(T)) and lambda(T) = T * U_ref(T).
    Tmax_pair is the largest T with dist >= farfield[0] * lambda(T);
    Tmin_pair the smallest T with dist <= farfield[1] * lambda(T).
    Outside the reference band U_ref is held flat at its nearest end value
    (np.interp extrapolation), so lambda grows linearly with T there.

    Parameters
    ----------
    dist : float
        Inter-station distance (km).
    T_ref, c_ref : arrays
        Reference periods (s) and phase velocities (km/s).
    farfield : tuple (min_wl, max_wl)

    Returns
    -------
    (Tmin_pair, Tmax_pair) in s; (nan, nan) if U_ref cannot be formed.
    """
    from phase_velocity import group_from_phase
    T_ref = np.asarray(T_ref, dtype=float)
    U_ref = group_from_phase(T_ref, np.asarray(c_ref, dtype=float))
    ok = np.isfinite(U_ref) & (U_ref > 0)
    if ok.sum() < 2:
        return np.nan, np.nan
    o = np.argsort(T_ref[ok])
    Tr, Ur = T_ref[ok][o], U_ref[ok][o]
    # dense log grid (relative step ~1e-4) well beyond any useful band
    T = np.geomspace(1e-3, 1e4, 160001)
    lam = T * np.interp(T, Tr, Ur)  # flat U_ref outside [Tr[0], Tr[-1]]
    lo, hi = farfield
    near = np.where(dist >= lo * lam)[0]
    far = np.where(dist <= hi * lam)[0] if hi else np.arange(len(T))
    Tmax = T[near[-1]] if len(near) else np.nan
    Tmin = T[far[0]] if len(far) else np.nan
    return float(Tmin), float(Tmax)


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


# ── Export (ported from Haute-Sorne phase_dispersion.py) ────────────────────

def load_bounds(path):
    """Read the rayleigh|fundamental entry of a k3 bounds JSON, or None."""
    if not path:
        return None
    import json
    with open(path) as fh:
        return json.load(fh).get('bounds', {}).get('rayleigh|fundamental')


def within_bounds(bounds, T, v):
    """Keep-mask for a k3 bounds curve (held flat outside its periods)."""
    keep = np.ones(len(T), dtype=bool)
    if not bounds:
        return keep
    for key, cmp in (('lower', np.greater_equal), ('upper', np.less_equal)):
        vv = sorted(bounds.get(key, []))
        if not vv:
            continue
        a = np.asarray(vv, dtype=float)
        edge = (np.full(len(T), a[0, 1]) if len(a) == 1 else
                np.interp(T, a[:, 0], a[:, 1], left=a[0, 1], right=a[-1, 1]))
        keep &= cmp(np.asarray(v, dtype=float), edge)
    return keep


def _aggregate(T, v, max_std):
    """Median per rounded CWT period; ok=False where std > max_std."""
    Tr = np.round(T, 4)
    per = np.unique(Tr)
    med, std, cnt = (np.zeros(len(per)) for _ in range(3))
    for k, t in enumerate(per):
        x = v[Tr == t]
        med[k], cnt[k] = np.median(x), len(x)
        std[k] = np.std(x, ddof=1) if len(x) > 1 else 0.0
    ok = ~((cnt >= 2) & (std > max_std))
    return per, med, std, cnt.astype(int), ok


def _curve(per, med, std, cnt, agree):
    return {'period': per, 'velocity': med, 'std': std, 'count': cnt,
            'dropped_by': np.where(agree, '', 'branch_disagreement'
                                   ).astype(object)}


def _in_band(period, band):
    if band is None:
        return np.zeros(len(period), dtype=int)
    return ((period >= band[0] - 0.005) &
            (period <= band[1] + 0.005)).astype(int)


def export_curves(p, dist, phase_vbounds=(0.2, 4.5),
                  group_vbounds=(0.2, 3.6), max_std=0.2,
                  phase_ff_min=None, band_phase=None, band_group=None,
                  phase_bounds=None, group_bounds=None, hankel=True):
    """
    Per-period phase and group curves (Haute-Sorne production export).

    Phase: QC-passed picks, Hankel-corrected per pick, export velocity
    bounds, median per CWT period, then the phase_ff_min gate (phase
    wavelengths dist/(c T)) and the k3 phase bounds on the medians.
    Group: QC-passed picks (argmax + topology), export velocity bounds,
    median per CWT period, k3 group bounds on the medians.

    Returns (phase, group) dicts of arrays: period, velocity, std, count,
    dropped_by ('' = kept), in_arm_band. Picks removed before the median
    are appended as rows of their own with their reason.
    """
    from phase_velocity import hankel_correction

    T_all = np.asarray(p['T_scale'], dtype=float)

    # ---- phase ----
    ok = np.asarray(p['phase_ok'], dtype=bool)
    T = T_all[ok]
    c = np.asarray(p['phase_velocity'], dtype=float)[ok]
    if hankel and len(c):
        c = hankel_correction(c, T, dist)
    lo, hi = phase_vbounds
    keep = (c >= lo) & (c <= hi)
    ph = _curve(*_aggregate(T[keep], c[keep], max_std))
    if phase_ff_min:
        with np.errstate(divide='ignore', invalid='ignore'):
            bad = (ph['dropped_by'] == '') & ~(
                dist / (ph['velocity'] * ph['period']) >= phase_ff_min)
        ph['dropped_by'][bad] = 'phase_ff%.1f' % phase_ff_min
    if phase_bounds:
        bad = (ph['dropped_by'] == '') & ~within_bounds(
            phase_bounds, ph['period'], ph['velocity'])
        ph['dropped_by'][bad] = 'k3_bound'
    for t, v in zip(T[~keep], c[~keep]):
        for k, x in (('period', t), ('velocity', v), ('std', 0.0),
                     ('count', 1), ('dropped_by', 'export_vbounds')):
            ph[k] = np.append(ph[k], x)

    # ---- group ----
    okg = np.asarray(p['group_ok'], dtype=bool)
    Tg = T_all[okg]
    U = np.asarray(p['group_velocity'], dtype=float)[okg]
    fin = np.isfinite(Tg)
    Tg, U = Tg[fin], U[fin]
    lo, hi = group_vbounds
    inb = (U >= lo) & (U <= hi)
    gr = _curve(*_aggregate(Tg[inb], U[inb], max_std))
    if group_bounds:
        bad = (gr['dropped_by'] == '') & ~within_bounds(
            group_bounds, gr['period'], gr['velocity'])
        gr['dropped_by'][bad] = 'k3_bound'

    ph['in_arm_band'] = _in_band(ph['period'], band_phase)
    gr['in_arm_band'] = _in_band(gr['period'], band_group)
    return ph, gr
