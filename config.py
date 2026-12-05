"""
Configuration for the CWT-based group- and phase-velocity dispersion
picking workflow.

Usage:
    import config as cfg
    cfg.load_yaml('configs/geonat.yaml')   # override defaults from YAML

All parameters have sensible defaults (GSE project). Call load_yaml()
before processing to override with project-specific values.
"""
import os
import re
import sys

# ============================================================================
# PATHS  -- edit these for each project
# ============================================================================

PROJECT_ROOT = '/srv/beegfs/scratch/users/h/henrymi/project/GSE'

# Directory containing stacked cross-correlation H5 files
CC_PATH = os.path.join(PROJECT_ROOT,
                       'noisepy/GSE_STACK/CFF_phase_only_one_bit/pws')

# StationXML file (needed only if you want to override H5 metadata)
STATIONXML = os.path.join(PROJECT_ROOT, 'metadata/SS_GSE_all_stations.xml')

# Output directories (created automatically)
OUTPUT_ROOT = os.path.join(PROJECT_ROOT, 'post/picking_CWT')
OUTPUT_DISP = os.path.join(OUTPUT_ROOT, 'dispersion_csv')
OUTPUT_PHASE = os.path.join(OUTPUT_ROOT, 'disp_phase')
OUTPUT_EXPORT = os.path.join(OUTPUT_ROOT, 'export')
OUTPUT_FIGS = os.path.join(OUTPUT_ROOT, 'ftan_figures')
OUTPUT_MERGED = os.path.join(OUTPUT_ROOT, 'merged')

# Network code used in filenames (e.g. "SS.19237_SS.24184.h5")
NETWORK = 'SS'

# Stack type inside the H5 file (key under AuxiliaryData/) used for the
# group-velocity FTAN image, picks and SNR
STACK_TYPE = 'Allstack_pws'

# Stack whose trace the phase velocity is measured on (at the group picks).
# PWS distorts phase, so the linear stack is used by default.
PHASE_STACK_TYPE = 'Allstack_linear'

# ============================================================================
# CWT / FTAN PARAMETERS
# ============================================================================

TMIN = 0.1
DT_PERIOD = 0.1
VG_MIN = 0.2
VG_MAX = 5.0
DVEL = 0.01
VAVE = 3.0

# ============================================================================
# PICKING PARAMETERS
# ============================================================================

PICK_METHODS = ['argmax', 'topology']
MAXGAP = 20
MIN_SEG = 5
MINLAMBDA = 1.0
TOPOLOGY_LIMIT = 0.6

# ============================================================================
# SNR PARAMETERS
# ============================================================================

SNR_ALPHA = 5
SNR_GAP_PERIODS = 2.0
SNR_MIN_NOISE_S = 10.0

# ============================================================================
# COMPONENTS AND LAGS
# ============================================================================

COMPONENTS = ['ZZ', 'RR', 'RZ', 'ZR', 'TT']
# Add 'GLR0' to COMPONENTS for the derived Rayleigh fundamental-mode trace
# G_LR0 (Nayak & Thurber 2020): phase-weighted stack of ZZ, RR and the
# 90-degree-shifted ZR, RZ of PHASE_STACK_TYPE. Its group picks, SNR and
# phase are all measured on that one trace.
GLR0_PWS_POWER = 2.0
LAG_TYPES = ['pos', 'neg', 'sym']
DO_PRODUCTS = True

# ============================================================================
# PHASE VELOCITY (Bensen et al. 2007)
# ============================================================================

DO_PHASE = True
PHASE_C_MIN = 0.3
PHASE_C_MAX = 3.5
PHASE_SNR_THRESH_DB = 5.0
# Model reference c(T): CSV with period,phase_velocity columns or a
# two-column text file (period, c). Required for phase velocity: without
# it the 2*pi cycle cannot be resolved and every phase value is NaN.
PHASE_REF_FILE = None
PHASE_REF_FALLBACK = None
PHASE_REF_MIN_PAIRS = 3
DO_HANKEL = True
# Components whose phase velocity is measured (and that build the pass-2
# reference). Others keep group picks, group QC and group export only
# (phase_velocity NaN, phase_ok 0). As in Haute-Sorne: phase on G_LR0 only
# (add 'GLR0' to COMPONENTS).
PHASE_COMPONENTS = ['GLR0']

# ============================================================================
# QUALITY CONTROL
# ============================================================================

QC_SNR_MIN = 5.0
QC_VBOUNDS = (0.2, 5.0)
QC_FARFIELD = (3.0, 10.0)
# Far-field as a per-pair period limit: keep T in [Tmin_pair, Tmax_pair]
# where dist = ff * T * U_ref(T) (U_ref from the phase reference curve),
# for group AND phase. False: per-pick test dist/(T*U_pick) (group only).
QC_FARFIELD_PER_PAIR = False
QC_BAND_EDGE_RUNGS = 1
QC_PHASE_GT_GROUP = True
QC_SCALE_DEDUPE = True
QC_PHASE_JUMP = 0.0
QC_PHASE_RIDGE = False
QC_PACKET_PERIODS = 1.0
QC_MAX_STD = 0.2

# ============================================================================
# EXPORT (one value per CWT period; Haute-Sorne production recipe)
# ============================================================================

EXPORT_PHASE_VBOUNDS = (0.2, 4.5)
EXPORT_GROUP_VBOUNDS = (0.2, 3.6)
EXPORT_PHASE_FF_MIN = None    # min phase wavelengths dist/(c*T); Haute-Sorne 1.5
EXPORT_BAND_PHASE = None      # (Tmin, Tmax) flagged in_arm_band; None = off
EXPORT_BAND_GROUP = None
PHASE_BOUNDS_FILE = None      # k3 bounds JSON (pick_vbounds.py), phase
GROUP_BOUNDS_FILE = None      # k3 bounds JSON, group

# ============================================================================
# DIAGNOSTIC FIGURES
# ============================================================================

PLOT_FTAN = True
MAX_FIGS = 0             # cap on PNGs in OUTPUT_FIGS for the whole run (0 = none)
PLOT_COMPONENTS = None   # list of components to plot, e.g. ['ZZ', 'TT']; None = all
PLOT_LAGS = None         # list of lags to plot, e.g. ['sym']; None = all
PLOT_SUMMARY = False     # per-pair multi-component summary figure

# ============================================================================
# MERGE / HISTOGRAM PARAMETERS
# ============================================================================

MERGE_SNR_THRESH = 5.0
MERGE_DLAMBDA_THRESH = 1.0

# ============================================================================
# SLURM (used by run_picking.slurm via create_filelist.sh)
# ============================================================================

SLURM = {}


# ============================================================================
# YAML loader
# ============================================================================

# Mapping from YAML key -> module-level variable name
_YAML_MAP = {
    'project_root':       'PROJECT_ROOT',
    'cc_path':            'CC_PATH',
    'stationxml':         'STATIONXML',
    'output_root':        'OUTPUT_ROOT',
    'output_disp':        'OUTPUT_DISP',
    'output_phase':       'OUTPUT_PHASE',
    'output_export':      'OUTPUT_EXPORT',
    'output_figs':        'OUTPUT_FIGS',
    'output_merged':      'OUTPUT_MERGED',
    'network':            'NETWORK',
    'stack_type':         'STACK_TYPE',
    'phase_stack_type':   'PHASE_STACK_TYPE',
    'tmin':               'TMIN',
    'dt_period':          'DT_PERIOD',
    'vg_min':             'VG_MIN',
    'vg_max':             'VG_MAX',
    'dvel':               'DVEL',
    'vave':               'VAVE',
    'pick_methods':       'PICK_METHODS',
    'maxgap':             'MAXGAP',
    'min_seg':            'MIN_SEG',
    'minlambda':          'MINLAMBDA',
    'topology_limit':     'TOPOLOGY_LIMIT',
    'snr_alpha':          'SNR_ALPHA',
    'snr_gap_periods':    'SNR_GAP_PERIODS',
    'snr_min_noise_s':    'SNR_MIN_NOISE_S',
    'components':         'COMPONENTS',
    'lag_types':          'LAG_TYPES',
    'glr0_pws_power':     'GLR0_PWS_POWER',
    'do_products':        'DO_PRODUCTS',
    'do_phase':           'DO_PHASE',
    'phase_c_min':        'PHASE_C_MIN',
    'phase_c_max':        'PHASE_C_MAX',
    'phase_snr_thresh_db': 'PHASE_SNR_THRESH_DB',
    'phase_ref_file':     'PHASE_REF_FILE',
    'phase_ref_fallback': 'PHASE_REF_FALLBACK',
    'phase_ref_min_pairs': 'PHASE_REF_MIN_PAIRS',
    'do_hankel':          'DO_HANKEL',
    'phase_components':   'PHASE_COMPONENTS',
    'qc_snr_min':         'QC_SNR_MIN',
    'qc_vbounds':         'QC_VBOUNDS',
    'qc_farfield':        'QC_FARFIELD',
    'qc_farfield_per_pair': 'QC_FARFIELD_PER_PAIR',
    'qc_band_edge_rungs': 'QC_BAND_EDGE_RUNGS',
    'qc_phase_gt_group':  'QC_PHASE_GT_GROUP',
    'qc_scale_dedupe':    'QC_SCALE_DEDUPE',
    'qc_phase_jump':      'QC_PHASE_JUMP',
    'qc_phase_ridge':     'QC_PHASE_RIDGE',
    'qc_packet_periods':  'QC_PACKET_PERIODS',
    'qc_max_std':         'QC_MAX_STD',
    'export_phase_vbounds': 'EXPORT_PHASE_VBOUNDS',
    'export_group_vbounds': 'EXPORT_GROUP_VBOUNDS',
    'export_phase_ff_min':  'EXPORT_PHASE_FF_MIN',
    'export_band_phase':    'EXPORT_BAND_PHASE',
    'export_band_group':    'EXPORT_BAND_GROUP',
    'phase_bounds_file':    'PHASE_BOUNDS_FILE',
    'group_bounds_file':    'GROUP_BOUNDS_FILE',
    'plot_ftan':          'PLOT_FTAN',
    'max_figs':           'MAX_FIGS',
    'plot_components':    'PLOT_COMPONENTS',
    'plot_lags':          'PLOT_LAGS',
    'plot_summary':       'PLOT_SUMMARY',
    'merge_snr_thresh':   'MERGE_SNR_THRESH',
    'merge_dlambda_thresh': 'MERGE_DLAMBDA_THRESH',
    'slurm':              'SLURM',  # read by the shell scripts
}

# Keys whose YAML lists should become tuples
_TUPLE_KEYS = {'qc_vbounds', 'qc_farfield', 'export_phase_vbounds',
               'export_group_vbounds', 'export_band_phase',
               'export_band_group'}


def _resolve_vars(raw, resolved):
    """Resolve ${var} references in string values."""
    if not isinstance(raw, str):
        return raw
    def _sub(m):
        ref = m.group(1)
        return str(resolved.get(ref, m.group(0)))
    return re.sub(r'\$\{(\w+)\}', _sub, raw)


def load_yaml(yaml_path):
    """Load a YAML config file and overwrite module globals.

    Supports ${output_root} style variable substitution within the YAML.
    YAML keys map to module globals via _YAML_MAP; unknown keys are
    reported with a warning and ignored.
    """
    import yaml

    with open(yaml_path) as f:
        raw = yaml.safe_load(f)

    if raw is None:
        return

    mod = sys.modules[__name__]

    # First pass: resolve variables in order (paths reference each other)
    resolved = {}
    for key in raw:
        val = raw[key]
        val = _resolve_vars(val, resolved)
        resolved[key] = val

    # Second pass: set module globals
    for key, val in resolved.items():
        if key not in _YAML_MAP:
            print(f'WARNING: unknown config key {key!r} in {yaml_path} '
                  '(ignored)')
            continue
        attr = _YAML_MAP[key]
        # Re-resolve in case of chained references
        val = _resolve_vars(val, resolved)
        # Convert lists to tuples where expected
        if key in _TUPLE_KEYS and isinstance(val, list):
            val = tuple(val)
        # Convert 'null' strings to None
        if val == 'null' or val is None:
            val = None
        setattr(mod, attr, val)

    print(f'Config loaded: {yaml_path}')
