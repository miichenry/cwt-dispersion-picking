"""
Configuration for the CWT-based group- and phase-velocity dispersion
picking workflow.

Adapt the paths and parameters below to your project before running.
"""
import os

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
OUTPUT_FIGS = os.path.join(OUTPUT_ROOT, 'ftan_figures')
OUTPUT_MERGED = os.path.join(OUTPUT_ROOT, 'merged')

# Network code used in filenames (e.g. "SS.19237_SS.24184.h5")
NETWORK = 'SS'

# Stack type inside the H5 file (key under AuxiliaryData/)
STACK_TYPE = 'Allstack_pws'

# ============================================================================
# CWT / FTAN PARAMETERS
# ============================================================================

# Minimum period (s) for the CWT filter bank
TMIN = 0.1

# Period step (s) for the output grid
DT_PERIOD = 0.1

# Group-velocity axis (km/s)
VG_MIN = 0.2
VG_MAX = 2.0
DVEL = 0.01

# Average velocity for Tmax = dist/VAVE (km/s)
VAVE = 3.0

# ============================================================================
# PICKING PARAMETERS
# ============================================================================

# Pick methods to run: "argmax", "topology", or both
PICK_METHODS = ['argmax', 'topology']

# Argmax picker: max jump in velocity bins between adjacent periods
MAXGAP = 3

# Argmax picker: minimum distance/wavelength ratio
MINLAMBDA = 1.0

# Topology picker: minimum persistence score (0-1)
TOPOLOGY_LIMIT = 0.3

# Narrowband Gaussian filter bandwidth parameter
SNR_ALPHA = 10

# ============================================================================
# COMPONENTS AND LAGS
# ============================================================================

# Components to process from the H5 file
COMPONENTS = ['ZZ', 'RR', 'RZ', 'ZR', 'TT']

# Lag types: 'sym' (symmetrised), 'pos' (causal), 'neg' (acausal)
LAG_TYPES = ['pos', 'neg', 'sym']

# Whether to compute geometric-mean component products
DO_PRODUCTS = True

# ============================================================================
# PHASE VELOCITY (Bensen et al. 2007)
# ============================================================================

# Enable phase-velocity measurement
DO_PHASE = True

# Plausible phase-velocity range (km/s)
PHASE_C_MIN = 0.3
PHASE_C_MAX = 3.5

# SNR threshold for group picks entering phase measurement (dB)
PHASE_SNR_THRESH_DB = 5.0

# Reference curve file (None = no reference on first pass)
PHASE_REF_FILE = None

# Minimum pairs for building the reference curve
PHASE_REF_MIN_PAIRS = 3

# Apply Hankel finite-distance correction
DO_HANKEL = True

# ============================================================================
# QUALITY CONTROL
# ============================================================================

# Minimum narrowband SNR (linear) to keep a pick
SNR_THRESH = 5.0

# Far-field criterion: min distance/wavelength for group picks
FARFIELD_MIN = 1.0

# Far-field criterion: max distance/wavelength for group picks
FARFIELD_MAX = 999.0

# Velocity bounds for QC (km/s)
QC_VMIN = 0.2
QC_VMAX = 5.0

# Phase must be faster than group (c > U)
QC_PHASE_GT_GROUP = True

# ============================================================================
# DIAGNOSTIC FIGURES
# ============================================================================

# Generate per-pair FTAN diagnostic plots (detailed multi-panel)
PLOT_FTAN = True

# Maximum number of figures to generate (0 = unlimited)
MAX_FIGS = 0

# ============================================================================
# MERGE / HISTOGRAM PARAMETERS
# ============================================================================

# SNR threshold for the merge step (narrowband Gaussian, linear)
MERGE_SNR_THRESH = 5.0

# Distance/wavelength ratio threshold
MERGE_DLAMBDA_THRESH = 1.0
