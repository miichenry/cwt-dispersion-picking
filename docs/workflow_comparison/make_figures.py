#!/usr/bin/env python3
"""
Figures for docs/workflow_comparison/workflow_comparison.md.

Every comparison is computed: the OLD NANT functions (noisepy/dispersion.py,
loaded from NANT_DIR) and the NEW functions of this repo run on the same
Haute-Sorne trace (HS_DIR), so the differences shown are those of the code.

    python docs/workflow_comparison/make_figures.py

Environment:
    HS_DIR    Haute-Sorne example folder (ccf_*.txt, ref_rayleigh_*.txt)
    NANT_DIR  NoisePy-ant-main folder (contains noisepy/dispersion.py)
Needs numpy, scipy, matplotlib, pandas, pycwt, findpeaks (no obspy: the old
module's colour-map import is stubbed). SciPy >= 1.14 removed interp2d, so
the old image is rebuilt with a bilinear-spline shim that, like interp2d,
holds the edge value outside the CWT grid.
"""
import importlib.util
import os
import sys
import tempfile
import types

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt                                   # noqa: E402
from matplotlib.patches import FancyBboxPatch                     # noqa: E402
import scipy.interpolate as si                                    # noqa: E402
import scipy.special                                              # noqa: E402
from scipy import fft                                             # noqa: E402
from scipy.signal import hilbert                                  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)
import config as cfg                                              # noqa: E402
import cwt_dispersion as cwt                                      # noqa: E402
import pick_dispersion as pdp                                     # noqa: E402
import quality_control as qcm                                     # noqa: E402
from phase_velocity import group_from_phase, hankel_correction    # noqa: E402

HS = os.environ.get('HS_DIR', os.path.expanduser(
    '~/Downloads/haute_sorne_picking'))
NANT = os.environ.get('NANT_DIR', os.path.expanduser(
    '~/Library/Mobile Documents/com~apple~CloudDocs/INVERT/codes/NANT_clean/'
    'NoisePy-ant-main'))
OUT = os.path.join(HERE, 'figures')
os.makedirs(OUT, exist_ok=True)

PAIR = 'SS.21109_SS.22251'
DIST = 19.637060                      # km (header of the HS ccf files)

# Old GEONAT parameters (NANT_codes/picking/GEONAT/dispersion_curves_GEONAT.py)
OLD = dict(Tmin=0.1, dT=0.1, vmin=0.2, vmax=5.0, dvel=0.01, maxgap=3,
           minlambda=1.0, topo_limit=0.3, alpha=10)
# New GEONAT parameters (configs/geonat.yaml)
NEW = dict(Tmin=0.1, dT=0.1, vmin=0.2, vmax=5.0, dvel=0.01, maxgap=20,
           min_seg=5, minlambda=1.0, topo_limit=0.6, alpha=5, vave=3.0)

plt.rcParams.update({'font.size': 10, 'axes.titlesize': 11,
                     'savefig.dpi': 160, 'figure.dpi': 100})
C_OLD, C_NEW = '#1f77b4', '#d62728'


def save(fig, name):
    path = os.path.join(OUT, name)
    fig.savefig(path, bbox_inches='tight')
    plt.close(fig)
    print('saved', os.path.relpath(path, REPO))


# ── Old NANT module ──────────────────────────────────────────────────────────

class _Interp2dShim:
    """scipy.interpolate.interp2d(x, y, z) (linear) as in old SciPy:
    bilinear spline on the sorted grid, edge values held outside it
    (FITPACK bisplev clamps the coordinates)."""

    def __init__(self, x, y, z, kind='linear'):
        x, y, z = np.asarray(x), np.asarray(y), np.asarray(z)
        ix, iy = np.argsort(x), np.argsort(y)
        self.x, self.y = x[ix], y[iy]
        self.s = si.RectBivariateSpline(self.x, self.y,
                                        z[np.ix_(iy, ix)].T, kx=1, ky=1)

    def __call__(self, xn, yn):
        xn = np.clip(np.sort(xn), self.x[0], self.x[-1])
        yn = np.clip(np.sort(yn), self.y[0], self.y[-1])
        return self.s(xn, yn).T


def load_old():
    for name in ('obspy', 'obspy.imaging', 'obspy.imaging.cm'):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules['obspy.imaging.cm'].pqlx = 'viridis'
    si.interp2d = _Interp2dShim
    path = os.path.join(NANT, 'noisepy', 'dispersion.py')
    spec = importlib.util.spec_from_file_location('nant_dispersion', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


old = load_old()


# ── Data ─────────────────────────────────────────────────────────────────────

def load_trace(comp):
    t, a = np.loadtxt(os.path.join(HS, f'ccf_{comp}_{PAIR}.txt'),
                      unpack=True)
    return t, a


t_hs, zz = load_trace('ZZ')
_, glr0 = load_trace('GLR0')
DT = t_hs[1] - t_hs[0]


def read_ref(path):
    try:
        d = pd.read_csv(path, comment='#')
        if d.shape[1] < 2 or not np.issubdtype(d.dtypes.iloc[0], np.number):
            raise ValueError
        T, c = d.iloc[:, 0].values, d.iloc[:, 1].values
    except ValueError:
        T, c = np.loadtxt(path, comments='#', unpack=True)[:2]
    o = np.argsort(T)
    return T[o], c[o]


REF_HS = read_ref(os.path.join(REPO, 'refs',
                               'ref_rayleigh_fundamental_phase_hautesorne.txt'))
REF_GLR0 = read_ref(os.path.join(REPO, 'refs', 'c_ref_geonat_glr0_test200.dat'))
REF_P1 = read_ref(os.path.join(REPO, 'refs', 'c_ref_geonat_pass1_test200.dat'))


def images(trace):
    a_old, per_o, vel_o = old.get_disp_image(
        trace, DIST, DT, Tmin=OLD['Tmin'], dT=OLD['dT'], vmin=OLD['vmin'],
        vmax=OLD['vmax'], dvel=OLD['dvel'], plot=False)
    a_new, per_n, vel_n, coi = cwt.get_disp_image(
        trace, DIST, DT, Tmin=NEW['Tmin'], dT=NEW['dT'], vmin=NEW['vmin'],
        vmax=NEW['vmax'], dvel=NEW['dvel'], vave=NEW['vave'])
    return (a_old, per_o, vel_o), (a_new, per_n, vel_n, coi)


def show(ax, amp, per, vel, title):
    ax.pcolormesh(per, vel, amp.T, cmap='inferno', shading='auto',
                  vmin=0, vmax=1, rasterized=True)
    ax.set(xlabel='Period T (s)', ylabel='Group velocity U (km/s)',
           title=title, xlim=(per[0], per[-1]), ylim=(vel[0], vel[-1]))


def old_picks(amp, per, vel):
    return old.extract_dispersion(amp, per, vel, DIST, vmax=OLD['vmax'],
                                  maxgap=OLD['maxgap'],
                                  minlambda=OLD['minlambda'])


def new_picks(amp, per, vel):
    return cwt.extract_dispersion(amp, per, vel, DIST, vmax=NEW['vmax'],
                                  maxgap=NEW['maxgap'],
                                  minlambda=NEW['minlambda'],
                                  min_seg=NEW['min_seg'])


IMG_OLD, IMG_NEW = images(zz)


# ── Fig 1: pipeline comparison ──────────────────────────────────────────────

def fig01():
    old_steps = [
        ('Input', 'PWS and linear stacks, each\npicked on its own; ZZ RR RZ ZR TT', 'same'),
        ('Trace window', 'cut to [d/vmax, d/vmin]\nno taper', 'diff'),
        ('Morlet CWT', '12 voices/octave,\n|W|² , interp2d (edge held)', 'diff'),
        ('Group picks', 'argmax: 15-period continuity\n3·dv gap, spike rule '
         'g[i]>g[i+1]\ntopology: limit 0.3', 'diff'),
        ('SNR', 'Gaussian α=10, signal 0.5–4.5 km/s,\nnoise one window before trace end',
         'diff'),
        ('COI', 'none', 'diff'),
        ('Phase velocity', 'none', 'diff'),
        ('QC', 'merge only: SNR > 5, d/λ > 1\n(d/λ per pick, with its own U)', 'diff'),
        ('Output', 'one big raw pick table', 'diff'),
    ]
    new_steps = [
        ('Input', 'PWS (group) + linear (phase)\nZZ RR RZ ZR TT + G_LR0', 'diff'),
        ('Trace window', '[d/vmax, d/vmin] Tukey 5 %\nfrom t = 0 (no cut)',
         'diff'),
        ('Morlet CWT', '12 voices/octave, |W|²,\nlinear grid, 0 outside CWT',
         'diff'),
        ('Group picks', 'argmax: segments ≥ 5 periods,\n20·dv gap, '
         'spike vs neighbour mean\ntopology: limit 0.6', 'diff'),
        ('SNR', 'Gaussian α=5, noise 2T after\nsignal, ≥ max(10 s, 5T)',
         'diff'),
        ('COI', 'T > COI(U) → drop pick and\nall longer periods', 'diff'),
        ('Phase velocity', 'Bensen 2007 at group arrival,\nN from reference,'
         ' Hankel', 'diff'),
        ('QC', 'SNR ≥ 5, v-bounds, per-pair\n2λ–10λ window, band edge, '
         'c > U,\nscale dedupe', 'diff'),
        ('Output', 'per-pair export (median curves)\n+ QC table + raw picks',
         'diff'),
    ]
    fig, ax = plt.subplots(figsize=(11, 12))
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.9, len(old_steps) + 0.6)
    ax.axis('off')
    for col, (x0, steps, head, colr) in enumerate(
            [(0.2, old_steps, 'OLD  NANT (noisepy/dispersion.py)', C_OLD),
             (5.2, new_steps, 'NEW  cwt-dispersion-picking', C_NEW)]):
        ax.text(x0 + 2.3, len(steps) + 0.25, head, ha='center', va='center',
                fontsize=12, weight='bold', color=colr)
        for i, (name, body, kind) in enumerate(steps):
            y = len(steps) - 1 - i
            fc = '#f4f4f4' if kind == 'same' else (
                '#e8f0fa' if col == 0 else '#fbe9e9')
            ax.add_patch(FancyBboxPatch((x0, y - 0.38), 4.6, 0.8,
                                        boxstyle='round,pad=0.02,rounding_size=0.08',
                                        fc=fc, ec=colr, lw=1.2))
            ax.text(x0 + 0.1, y + 0.3, name, weight='bold', va='top',
                    fontsize=9.5)
            ax.text(x0 + 1.55, y + 0.02, body, va='center', fontsize=8.6)
            if i:
                ax.annotate('', (x0 + 2.3, y + 0.42), (x0 + 2.3, y + 0.62),
                            arrowprops=dict(arrowstyle='->', color='0.4'))
    ax.text(5, -0.75, 'Grey: unchanged.  Coloured: changed or new.',
            ha='center', fontsize=9, color='0.3')
    save(fig, 'fig01_pipeline_comparison.png')


# ── Fig 2: FTAN image construction ──────────────────────────────────────────

def fig02():
    (ao, po, vo), (an, pn, vn, coi) = IMG_OLD, IMG_NEW
    fig = plt.figure(figsize=(13, 8.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.7, 1])
    ax = fig.add_subplot(gs[0, :])
    n = len(zz)
    i1 = max(int(DIST / NEW['vmax'] / DT), 10)
    i2 = min(int(DIST / NEW['vmin'] / DT), n // 2)
    tuk = np.zeros(n)
    tuk[i1:i2] = __import__('scipy').signal.windows.tukey(i2 - i1, 0.05)
    ax.plot(t_hs, zz / np.abs(zz).max(), 'k', lw=0.6, label='ZZ (linear, sym)')
    ax.plot(t_hs, tuk, color=C_NEW, lw=1.2, label='new: Tukey taper, CWT from t=0')
    ax.axvspan(t_hs[i1], t_hs[i2], color=C_OLD, alpha=0.12,
               label='old: trace cut to this window before the CWT')
    for v in (1, 2, 3):
        ax.axvline(DIST / v, color='0.6', ls=':', lw=0.8)
        ax.text(DIST / v, 1.05, f'{v} km/s', ha='center', fontsize=8,
                color='0.4')
    ax.set(xlim=(0, t_hs[i2] * 1.15), ylim=(-1.1, 1.2), xlabel='Lag time (s)',
           ylabel='normalised',
           title=f'(a) Input trace {PAIR}, d = {DIST:.2f} km')
    ax.legend(loc='lower right', fontsize=8)
    a1 = fig.add_subplot(gs[1, 0])
    show(a1, ao, po, vo, '(b) OLD image: cut trace, interp2d (edge held)')
    a2 = fig.add_subplot(gs[1, 1])
    show(a2, an, pn, vn, '(c) NEW image: tapered trace, 0 outside CWT, COI')
    a2.plot(coi, vn, 'c--', lw=1.3, label='cone of influence T = COI(U)')
    a2.legend(loc='upper right', fontsize=8)
    for a in (a1, a2):
        a.axvline(DIST / 3.0, color='w', ls=':', lw=0.8)
    save(fig, 'fig02_ftan_image.png')


# ── Fig 3: argmax picker ─────────────────────────────────────────────────────

def synthetic_image(per, vel):
    """Ridge with a rising branch, a falling branch (Airy-like hump) and a
    one-period spike."""
    U = 1.2 + 1.6 * np.exp(-((per - 2.2) / 1.1) ** 2) + 0.05 * per
    U[np.argmin(np.abs(per - 3.4))] += 0.6           # spike
    amp = np.exp(-((vel[None, :] - U[:, None]) / 0.08) ** 2)
    return amp, U


def fig03():
    (ao, po, vo), (an, pn, vn, _) = IMG_OLD, IMG_NEW
    ppo, gvo, _ = old_picks(an, pn, vn)
    ppn, gvn, _ = new_picks(an, pn, vn)
    per = np.arange(0.2, 5.0, 0.1)
    vel = np.arange(0.2, 5.0, 0.01)
    amp, U = synthetic_image(per, vel)
    so_p, so_g, _ = old.extract_dispersion(amp, per, vel, 100.0, vmax=5.0,
                                           maxgap=3, minlambda=1.0)
    sn_p, sn_g, _ = cwt.extract_dispersion(amp, per, vel, 100.0, vmax=5.0,
                                           maxgap=20, minlambda=1.0,
                                           min_seg=5)
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    show(axs[0], an, pn, vn, '(a) Same image, old vs new argmax picker')
    axs[0].plot(ppo, gvo, 'o', mfc='none', mec='c', ms=7,
                label=f'old (maxgap 3·dv, 15-period run): {len(ppo)}')
    axs[0].plot(ppn, gvn, '.', color=C_NEW, ms=7,
                label=f'new (maxgap 20·dv, segment ≥ 5): {len(ppn)}')
    axs[0].legend(loc='upper right', fontsize=8)
    ax = axs[1]
    ax.pcolormesh(per, vel, amp.T, cmap='Greys', shading='auto',
                  rasterized=True)
    ax.plot(per, U, color='0.5', lw=0.8, label='true ridge')
    ax.plot(so_p, so_g, 'o', mfc='none', mec=C_OLD, ms=8,
            label=f'old kept: {len(so_p)} of {len(per)}')
    ax.plot(sn_p, sn_g, '.', color=C_NEW, ms=7,
            label=f'new kept: {len(sn_p)} of {len(per)}')
    ax.set(xlabel='Period T (s)', ylabel='U (km/s)', ylim=(0.8, 3.6),
           title='(b) Synthetic ridge: hump, falling branch, spike at 3.4 s')
    ax.legend(loc='upper right', fontsize=8)
    save(fig, 'fig03_argmax_picker.png')


# ── Fig 4: SNR windows ───────────────────────────────────────────────────────

def nb_env(trace, T, alpha):
    nfft = fft.next_fast_len(len(trace))
    spec = fft.fft(trace, n=nfft)
    w = 2 * np.pi * np.abs(fft.fftfreq(nfft, DT))
    wn = 2 * np.pi / T
    f = fft.ifft(spec * np.exp(-alpha * ((w - wn) / wn) ** 2), n=nfft)
    return np.abs(hilbert(f.real[:len(trace)]))


def fig04():
    fig, axs = plt.subplots(2, 2, figsize=(13, 8.5),
                            gridspec_kw={'width_ratios': [1.6, 1],
                                         'hspace': 0.35})
    for row, T in enumerate((0.5, 2.0)):
        ax = axs[row, 0]
        n = len(zz)
        # old windows (defaults vmin 0.5, vmax 4.5 inside nb_filt_gauss)
        s0, s1 = int(DIST / 4.5 / DT), int(DIST / 0.5 / DT)
        n0 = n - 2 * (s1 - s0)
        # new windows
        ns0, ns1 = int(DIST / NEW['vmax'] / DT), int(DIST / NEW['vmin'] / DT)
        nn0 = ns1 + int(np.ceil(2.0 * T / DT))
        nn1 = min(n, nn0 + (ns1 - ns0))
        e_old = nb_env(zz, T, OLD['alpha'])
        e_new = nb_env(zz, T, NEW['alpha'])
        ax.plot(t_hs, e_old / e_old.max(), color=C_OLD, lw=0.9,
                label='envelope, α = 10 (old)')
        ax.plot(t_hs, e_new / e_new.max(), color=C_NEW, lw=0.9,
                label='envelope, α = 5 (new)')
        ax.axvspan(t_hs[s0], t_hs[min(s1, n - 1)], color=C_OLD, alpha=0.10)
        ax.axvspan(t_hs[max(n0, 0)], t_hs[min(n0 + s1 - s0, n - 1)],
                   color=C_OLD, alpha=0.30, label='old noise window')
        ax.axvspan(t_hs[ns0], t_hs[min(ns1, n - 1)], fc='none', ec=C_NEW,
                   hatch='//', lw=0, alpha=0.5, label='new signal window')
        if nn1 > nn0:
            ax.axvspan(t_hs[nn0], t_hs[nn1 - 1], color=C_NEW, alpha=0.25,
                       label='new noise window (2T gap)')
        ax.set(xlabel='Lag time (s)', ylabel='normalised envelope',
               title=f'({"ab"[row]}) T = {T} s', yscale='log',
               ylim=(1e-3, 1.5), xlim=(0, t_hs[-1]))
        ax.legend(fontsize=7.5, loc='upper right', ncol=2)
    per = np.arange(0.2, 6.0, 0.1)
    so, _ = old.nb_filt_gauss(zz, DT, 1 / per, DIST, alpha=OLD['alpha'])
    sn, _ = cwt.nb_filt_gauss(zz, DT, 1 / per, DIST, alpha=NEW['alpha'],
                              vmin=NEW['vmin'], vmax=NEW['vmax'])
    ax = axs[0, 1]
    ax.semilogy(per, so, 'o-', color=C_OLD, ms=3, label='old')
    ax.semilogy(per, sn, 'o-', color=C_NEW, ms=3, label='new')
    ax.axhline(5, color='k', ls=':', lw=0.8)
    ax.text(per[-1], 5.4, 'QC threshold 5', ha='right', fontsize=8)
    ax.set(xlabel='Period T (s)', ylabel='narrowband SNR',
           title='(c) SNR(T) for the same trace')
    ax.legend(fontsize=8)
    axs[1, 1].axis('off')
    axs[1, 1].text(0, 0.95, 'SNR(T) = max env[signal] / rms env[noise]\n\n'
                   'Old: signal 0.5–4.5 km/s (fixed),\nnoise = a window of the '
                   'same length\nending one window before the trace end.\n\n'
                   'New: signal vmin–vmax of the image,\nnoise starts 2T after '
                   'the signal ends\n(no coda leakage), SNR = NaN if\nless than '
                   'max(10 s, 5T) of noise.', va='top', fontsize=9,
                   family='monospace')
    save(fig, 'fig04_snr_windows.png')


# ── Fig 5: cone of influence ────────────────────────────────────────────────

def fig05():
    an, pn, vn, coi = IMG_NEW
    pp, gv, sc = new_picks(an, pn, vn)
    kp, kg, _ = cwt.remove_coi(pp, gv, sc, vn, coi)
    inside = np.array([pp[i] > coi[np.argmin(np.abs(vn - gv[i]))]
                       for i in range(len(pp))])
    fig, ax = plt.subplots(figsize=(8, 5.5))
    show(ax, an, pn, vn, 'Cone of influence: new rule (Haute-Sorne)')
    ax.fill_betweenx(vn, coi, pn[-1], color='w', alpha=0.25)
    ax.plot(coi, vn, 'c--', lw=1.4, label='COI: T_coi(U)  (Torrence & Compo 1998)')
    ax.plot(pp, gv, 'x', color='c', ms=5, label='argmax picks before the COI rule')
    ax.plot(pp[inside], gv[inside], 's', mfc='none', mec='c', ms=8,
            label='inside the cone')
    ax.plot(kp, kg, '.', color=C_NEW, ms=8,
            label='kept: curve stops at first COI period')
    ax.legend(loc='upper right', fontsize=8)
    save(fig, 'fig05_coi.png')


# ── Fig 6: far-field period window ──────────────────────────────────────────

def fig06():
    Tr, cr = REF_GLR0
    d = np.linspace(0.3, 25, 300)
    lim = {ff: np.array([qcm.farfield_period_limits(x, Tr, cr, (ff, 1e9))[1]
                         for x in d]) for ff in (1.0, 2.0, 3.0)}
    tmin10 = np.array([qcm.farfield_period_limits(x, Tr, cr, (0.0, 10.0))[0]
                       for x in d])
    U = group_from_phase(Tr, cr)
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    ax = axs[0]
    ax.fill_between(d, tmin10, lim[2.0], color=C_NEW, alpha=0.18,
                    label='new usable band: 2λ ≤ d ≤ 10λ')
    ax.plot(d, lim[2.0], color=C_NEW, lw=2, label='new Tmax_pair (d = 2λ)')
    ax.plot(d, lim[3.0], color=C_NEW, lw=1, ls='--', label='d = 3λ (earlier)')
    ax.plot(d, tmin10, color=C_NEW, lw=1, ls=':', label='new Tmin_pair (d = 10λ)')
    ax.plot(d, lim[1.0], color=C_OLD, lw=2, label='old merge cut d/λ > 1 (drawn with U_ref;\n  the old code used each pick\'s own U)')
    ax.plot(d, d / 3.0, color='0.3', lw=1, ls='-.',
            label='image edge Tmax = d/3 km/s (both)')
    ax.set(xlabel='Inter-station distance d (km)', ylabel='Period T (s)',
           ylim=(0, 6), xlim=(0, 25),
           title='(a) Period window per pair (λ = T·U_ref(T), GEONAT ref)')
    ax.legend(fontsize=8, loc='upper left')
    ax = axs[1]
    ax.plot(Tr, cr, color='k', label='c_ref(T)  (G_LR0, GEONAT)')
    ax.plot(Tr, U, color='0.5', ls='--', label='U_ref = c / (1 + (T/c) dc/dT)')
    ax.plot(Tr, 2 * Tr * U, color=C_NEW, label='2λ = 2·T·U_ref (km)')
    ax.set(xlabel='Period T (s)', ylabel='km/s   or   km',
           title='(b) Reference and wavelength used for the window')
    ax.legend(fontsize=8)
    save(fig, 'fig06_farfield_window.png')


# ── Fig 7: G_LR0 vs ZZ ───────────────────────────────────────────────────────

def fig07():
    an, pn, vn, _ = IMG_NEW
    ag, pg, vg, _ = cwt.get_disp_image(glr0, DIST, DT, Tmin=NEW['Tmin'],
                                       dT=NEW['dT'], vmin=NEW['vmin'],
                                       vmax=NEW['vmax'], dvel=NEW['dvel'],
                                       vave=NEW['vave'])
    fig = plt.figure(figsize=(13, 8))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.6, 1])
    ax = fig.add_subplot(gs[0, :])
    m = t_hs < DIST / 0.5
    ax.plot(t_hs[m], zz[m] / np.abs(zz[m]).max(), 'k', lw=0.7, label='ZZ')
    ax.plot(t_hs[m], glr0[m] / np.abs(glr0[m]).max() - 1.5, color=C_NEW,
            lw=0.7, label='G_LR0 (offset)')
    ax.set(xlabel='Lag time (s)', yticks=[],
           title='(a) ZZ and G_LR0 = PWS{ZZ, RR, +sgn(t)H[ZR], −sgn(t)H[RZ]}')
    ax.legend(fontsize=8, loc='upper right')
    for k, (a, p, v, ttl) in enumerate(((an, pn, vn, '(b) ZZ'),
                                        (ag, pg, vg, '(c) G_LR0'))):
        axk = fig.add_subplot(gs[1, k])
        show(axk, a, p, v, ttl)
        pp, gv, _ = new_picks(a, p, v)
        axk.plot(pp, gv, '.', color='c', ms=6, label='argmax picks')
        axk.legend(fontsize=8, loc='upper right')
    save(fig, 'fig07_glr0.png')


# ── Run the new pipeline on the HS G_LR0 trace (for figs 8, 11) ─────────────

def run_new_pipeline():
    out = tempfile.mkdtemp(prefix='wfcmp_')
    cfg.load_yaml(os.path.join(REPO, 'configs', 'geonat.yaml'))
    full = np.concatenate([glr0[::-1], glr0[1:]])

    def read_h5(sfile, stack_types, components):
        data = {s: {'ZZ': full} for s in stack_types}
        return ({'dist': DIST, 'dt': DT, 'maxlag': t_hs[-1], 'azi': 0.0,
                 'baz': 180.0}, data)

    pdp.read_h5 = read_h5
    for k, v in dict(OUTPUT_DISP=f'{out}/disp', OUTPUT_PHASE=f'{out}/phase',
                     OUTPUT_EXPORT=f'{out}/export', OUTPUT_FIGS=f'{out}/figs',
                     OUTPUT_MERGED=f'{out}/merged', COMPONENTS=['ZZ'],
                     LAG_TYPES=['sym'], DO_PRODUCTS=False, PLOT_FTAN=False,
                     PLOT_SUMMARY=False, PHASE_COMPONENTS=['ZZ'],
                     PHASE_REF_FILE=os.path.join(
                         REPO, 'refs',
                         'ref_rayleigh_fundamental_phase_hautesorne.txt')
                     ).items():
        setattr(cfg, k, v)
    pdp.process_pair(f'/x/{PAIR}.h5')
    return pd.read_csv(f'{out}/phase/{PAIR}_phase.csv')


def fig08(q):
    p = q[(q.phase_ok == 1)].sort_values('T_scale')
    Tr, cr = REF_HS
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    ax = axs[0]
    T = np.linspace(0.3, 5, 200)
    cref = np.interp(T, Tr, cr, left=np.nan, right=np.nan)
    for N, ls in ((-2, ':'), (-1, '-'), (1, '-'), (2, ':')):
        den = 1 / cref + N * T / DIST
        cN = np.where(den > 0, 1 / np.where(den > 0, den, 1), np.nan)
        cN[(cN < 0.8) | (cN > 4.0)] = np.nan
        ax.plot(T, cN, ls=ls, color='0.55', lw=1)
        ok = np.where(np.isfinite(cN))[0]
        if len(ok):
            i = ok[-1]
            ax.text(T[i] + 0.03, cN[i], f'N{N:+d}', fontsize=8, color='0.4',
                    va='center')
    ax.plot(Tr, cr, 'k--', lw=1.5, label='reference c_ref(T) (Haute-Sorne)')
    allp = q[np.isfinite(q.phase_velocity)]
    ax.plot(allp.T_scale, allp.phase_velocity, '.', color='0.75', ms=4,
            label='all phase measurements')
    ax.plot(p.T_scale, p.phase_velocity, 'o', color=C_NEW, ms=4,
            label='phase_ok (after QC)')
    ax.set(xlabel='Period T (s)', ylabel='Phase velocity c (km/s)',
           ylim=(0.8, 4.0), xlim=(0.3, 5.2),
           title=f'(a) Cycle branches c_N, d = {DIST:.1f} km')
    ax.legend(fontsize=8, loc='upper left')
    ax = axs[1]
    Tg, cg = REF_GLR0
    for dd, col in ((3, '#9467bd'), (8, '#2ca02c'), (15, '#ff7f0e'),
                    (22, '#8c564b')):
        ax.plot(Tg, cg ** 2 * Tg / dd, color=col, label=f'd = {dd} km')
    ax.axhline(0.1, color='k', ls=':', lw=0.8)
    ax.set(xlabel='Period T (s)', ylabel='Δc ≈ c²T/d  (km/s)',
           yscale='log', title='(b) Spacing between adjacent branches '
           '(GEONAT c_ref)')
    ax.legend(fontsize=8)
    save(fig, 'fig08_phase_branches.png')


def fig09():
    x = np.linspace(0.5 * 2 * np.pi, 10 * 2 * np.pi, 400)     # kr
    exact = scipy.special.hankel2(0, x)
    far = np.sqrt(2 / (np.pi * x)) * np.exp(-1j * (x - np.pi / 4))
    dphi = np.angle(far * np.conj(exact))
    r_lam = x / (2 * np.pi)
    c0 = 2.0
    T = 1.0
    dist = r_lam * c0 * T
    cc = np.array([hankel_correction(np.array([c0]), np.array([T]), dd)[0]
                   for dd in dist])
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.5))
    axs[0].plot(r_lam, np.abs(dphi), 'k', label='|arg(far·conj(H₀⁽²⁾))| (exact)')
    axs[0].plot(r_lam, 1 / (8 * x), 'r--', label='1/(8kr) (asymptote)')
    axs[0].set(xlabel='d/λ', ylabel='δφ (rad)', title='(a) Phase error of the '
               'far-field form of H₀⁽²⁾(kr)', yscale='log')
    axs[0].legend(fontsize=8)
    axs[1].plot(r_lam, 100 * (cc - c0) / c0, color=C_NEW)
    for rl in (1.1, 1.5, 2.0, 3.0):
        i = np.argmin(np.abs(r_lam - rl))
        axs[1].plot(r_lam[i], 100 * (cc[i] - c0) / c0, 'ko', ms=4)
        axs[1].annotate(f'{100 * (cc[i] - c0) / c0:.2f} % at {rl}λ',
                        (r_lam[i], 100 * (cc[i] - c0) / c0),
                        textcoords='offset points', xytext=(8, -12),
                        fontsize=8)
    axs[1].axvline(2.0, color='0.5', ls=':', lw=0.8)
    axs[1].set(xlabel='d/λ', ylabel='Δc / c (%)',
               title='(b) Hankel correction applied to c')
    save(fig, 'fig09_hankel.png')


def fig10(q):
    order = ['', 'snr', 'vbounds', 'farfield', 'band_edge']
    names = {'': 'passed', 'snr': 'SNR < 5', 'vbounds': 'velocity bounds',
             'farfield': 'outside 2λ–10λ window', 'band_edge': 'band edge'}
    cols = {'': C_NEW, 'snr': '#7f7f7f', 'vbounds': '#bcbd22',
            'farfield': '#17becf', 'band_edge': '#9467bd'}
    fig, axs = plt.subplots(1, 2, figsize=(13, 5))
    ax = axs[0]
    gk = q.group_killer.fillna('')
    for k in order:
        s = q[gk == k]
        ax.plot(s.nominal_period, s.group_velocity, '.', ms=4,
                color=cols.get(k, 'k'), label=f'{names.get(k, k)} ({len(s)})')
    other = q[~gk.isin(order)]
    if len(other):
        ax.plot(other.nominal_period, other.group_velocity, '.', ms=4,
                color='k', label=f'other ({len(other)})')
    ax.set(xlabel='Period T (s)', ylabel='U (km/s)',
           title='(a) Group picks by first failed gate')
    ax.legend(fontsize=8)
    ax = axs[1]
    pk = q.phase_killer.fillna('')
    pv = q[np.isfinite(q.phase_velocity)]
    pk = pk[pv.index]
    for k in sorted(pk.unique(), key=lambda s: (s != '', s)):
        s = pv[pk == k]
        ax.plot(s.T_scale, s.phase_velocity, '.', ms=5,
                label=f'{k or "passed"} ({len(s)})',
                color=C_NEW if k == '' else None)
    ax.set(xlabel='Period T (s)', ylabel='c (km/s)', ylim=(0.5, 5),
           title='(b) Phase measurements by first failed gate')
    ax.legend(fontsize=8)
    save(fig, 'fig10_qc_gates.png')


def fig11():
    fig, ax = plt.subplots(figsize=(8, 5))
    for (T, c), lab, col in ((REF_HS, 'Haute-Sorne (VSG, mode-separated)',
                              'k'),
                             (REF_P1, 'GEONAT pass 1: all components, 200 '
                              'pairs (superseded)', '#7f7f7f'),
                             (REF_GLR0, 'GEONAT G_LR0, 200 pairs (current)',
                              C_NEW)):
        ax.plot(T, c, color=col, lw=1.6, label=lab)
    Tg, cg = REF_GLR0
    ax.plot(Tg, group_from_phase(Tg, cg), color=C_NEW, ls='--', lw=1,
            label='U from the current c_ref')
    ax.set(xlabel='Period T (s)', ylabel='velocity (km/s)',
           title='Reference curves used to choose the cycle count N')
    ax.legend(fontsize=8)
    save(fig, 'fig11_reference_curves.png')


if __name__ == '__main__':
    fig01()
    fig02()
    fig03()
    fig04()
    fig05()
    fig06()
    fig07()
    q = run_new_pipeline()
    fig08(q)
    fig09()
    fig10(q)
    fig11()
