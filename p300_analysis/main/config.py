"""
Configuration and constants for the EEG event-preparation / ERP / TRCA pipeline.

Nothing here has side effects; it only defines settings used by the other
modules (event_matching, timing_and_conditions, diagnostic_plots, epoching,
erp_plots, trca_pipeline) and by main.py.
"""

from pathlib import Path

# ----------------------------------------------------------------------
# INPUT FILES
# ----------------------------------------------------------------------

TARGET_CENTER = 0
TARGET_PERSON = 1

DATA_FOLDERS_DICT = {
    0: ['2026_07_24', '2026_07_31_1', '2026_07_31_2', '2026_08_06_1', '2026_08_06_2'],
    1: ['2026_08_03', '2026_08_08', '2026_08_10', '2026_08_11']
}

BASE_FOLDER = f"data/center_{TARGET_CENTER}/{DATA_FOLDERS_DICT[TARGET_CENTER][TARGET_PERSON]}/"

JSON_FILE = BASE_FOLDER + "timestamps.json"
BDF_FILE = BASE_FOLDER + "rec.bdf"

# Numeric code produced by mne.events_from_annotations()
EEG_EVENT_ID = 1

# JSON timestamps are in milliseconds
PC_TIMESTAMP_TO_SECONDS = 1.0 / 1000.0

# ----------------------------------------------------------------------
# STRUCTURAL CLEANING
# ----------------------------------------------------------------------
REMOVE_SECOND_REF_IN_TRUE_REF_REF = True
REMOVE_FIRST_STIM_AFTER_INPUT_END = True
REMOVE_UNPAIRED_REFERENCES = True

# If True, also remove Test events whose paired Reference was removed.
# Default False:
#   keep valid Test epochs even if their Reference onset was invalid after input.
KEEP_ONLY_COMPLETE_PAIRS = False

STIM_TYPES = {"Reference", "Test"}
INPUT_TYPES = {"input_start", "input_end"}

# ----------------------------------------------------------------------
# TIMING
# ----------------------------------------------------------------------
# Timing diagnostics only.
# No markers are removed by this threshold unless FILTER_BY_TIMING=True.
MAX_RESIDUAL_MS = 50.0
FILTER_BY_TIMING = False

# Fit:
#     pc_time ~= a * eeg_time + b
# to account for clock offset + slow clock drift.
USE_AFFINE_CLOCK_FIT = True

# ----------------------------------------------------------------------
# OUTPUTS: only marker tables/arrays, never EEG data.
# ----------------------------------------------------------------------
OUTPUT_DIR = Path("prepared_events")

METADATA_CSV = OUTPUT_DIR / "events_metadata.csv"
PAIRING_DEBUG_CSV = OUTPUT_DIR / "pairing_debug.csv"
EVENTS_NPY = OUTPUT_DIR / "events_clean.npy"
EVENTS_CONDITIONED_NPY = OUTPUT_DIR / "events_conditioned.npy"
EVENT_ID_JSON = OUTPUT_DIR / "event_id.json"

PLOT_INTERVALS = OUTPUT_DIR / "01_inter_event_intervals.png"
PLOT_RESIDUALS = OUTPUT_DIR / "02_pc_vs_eeg_residuals.png"
PLOT_RESIDUAL_HIST = OUTPUT_DIR / "03_residual_histogram.png"
PLOT_COUNTS = OUTPUT_DIR / "04_condition_counts.png"

# ----------------------------------------------------------------------
# EPOCH / ERP SETTINGS
# ----------------------------------------------------------------------
# Reference and Test are intentionally NOT separated at the analysis stage.
# Both receive the same direction/dE labels and are pooled into one condition.
EPOCH_TMIN = -0.2
EPOCH_TMAX = 0.8
BASELINE = (-0.2, 0.0)

# Channels to plot. The script resolves exact or case-insensitive names.
ERP_CHANNELS = ["Oz", "Cz"]

# Standard MNE montage used for sensor coordinates / TRCA topographies.
MONTAGE_NAME = "standard_1020"

# Automatically normalize common NeoRec/reference suffixes in EEG names:
#   Oz-A1A2 -> Oz
#   Cz-A1   -> Cz
# and normalize 10-20 capitalization such as Po7 -> PO7.
NORMALIZE_CHANNEL_NAMES = True

# Optional preprocessing before epoching.
# None = do not filter.
L_FREQ = None
H_FREQ = None

# Reject epochs overlapping MNE annotations marked as bad.
REJECT_BY_ANNOTATION = True

# Plot settings
ERP_PLOT_DIR = OUTPUT_DIR / "erp_direction_contrast"
EPOCH_COUNTS_CSV = OUTPUT_DIR / "epoch_counts_direction_dE.csv"

# Optional common average reference (CAR)
APPLY_COMMON_AVERAGE_REFERENCE = False
CAR_EXCLUDE_CHANNELS = ["A1", "A2"]

# ----------------------------------------------------------------------
# TRCA
# ----------------------------------------------------------------------
RUN_TRCA = True
TRCA_N_COMPONENTS = 4
TRCA_FIT_TMIN = 0.10
TRCA_FIT_TMAX = 0.50
TRCA_REG = 1e-6
TRCA_MIN_TRIALS = 5
TRCA_PLOT_PATTERNS = True

TRCA_OUTPUT_DIR = OUTPUT_DIR / "trca"
TRCA_DIRECTION_DIR = TRCA_OUTPUT_DIR / "by_direction"
TRCA_GLOBAL_DIR = TRCA_OUTPUT_DIR / "all_directions_average"
TRCA_PATTERN_DIR = TRCA_OUTPUT_DIR / "patterns"
TRCA_EIGENVALUES_CSV = TRCA_OUTPUT_DIR / "trca_eigenvalues.csv"

# ----------------------------------------------------------------------
# PLOT OUTPUT MODE
# ----------------------------------------------------------------------
# If False, figures are shown interactively and not saved.
SAVE_PLOTS = False
