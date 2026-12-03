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
VG_MAX = 5.0
DVEL = 0.01

# Average velocity for Tmax = dist/VAVE (km/s)
VAVE = 3.0

# ============================================================================
# PICKING PARAMETERS
# ============================================================================

# Pick methods to run: "argmax", "topology", or both
PICK_METHODS = ['argmax', 'topology']

# Argmax picker: max jump in velocity bins between adjacent periods
MAXGAP = 20

# Argmax picker: minimum number of consecutive periods for a valid segment
MIN_SEG = 5

# Argmax picker: minimum distance/wavelength ratio
MINLAMBDA = 1.0

# Topology picker: minimum persistence score (0-1)
TOPOLOGY_LIMIT = 0.3

# ============================================================================
# SNR PARAMETERS
# ============================================================================

# Narrowband Gaussian filter bandwidth parameter
SNR_ALPHA = 5

# Gap between signal end and noise start (in periods of the filter)
SNR_GAP_PERIODS = 2.0

# Minimum noise window duration (s). SNR is NaN if less is available.
SNR_MIN_NOISE_S = 10.0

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
# Set to the path of c_ref.dat after running step0_phase_pass2.py
PHASE_REF_FILE = None

# Fallback reference curve file (None = single reference only)
# For lateral contrast (e.g. Rhine Graben), supply a second reference
PHASE_REF_FALLBACK = None

# Minimum pairs for building the reference curve
PHASE_REF_MIN_PAIRS = 3

# Apply Hankel finite-distance correction
DO_HANKEL = True

# ============================================================================
# QUALITY CONTROL
# ============================================================================

# Minimum narrowband SNR (linear) to keep a pick
QC_SNR_MIN = 5.0

# Velocity bounds for QC (km/s)
QC_VBOUNDS = (0.2, 5.0)

# Far-field criterion for group picks: distance/wavelength range
# Bensen et al. (2007) recommends 3-10 wavelengths for group velocity
QC_FARFIELD = (3.0, 10.0)

# Band-edge gate: reject periods within this many CWT rungs of Tmax
QC_BAND_EDGE_RUNGS = 1

# Phase must be faster than group (c > U)
QC_PHASE_GT_GROUP = True

# Scale deduplication: keep one phase value per CWT scale
QC_SCALE_DEDUPE = True

# Phase jump gate (0 = off): max fractional rise of c between CWT periods
QC_PHASE_JUMP = 0.0

# Phase ridge gate: drop phase pieces on wrong 2pi crest
QC_PHASE_RIDGE = False

# Arrival-time jump (in periods) that separates wave packets
QC_PACKET_PERIODS = 1.0

# Export aggregation: max std (km/s) before flagging a period as disagreement
QC_MAX_STD = 0.2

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
