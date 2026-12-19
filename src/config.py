"""Central configuration constants for the PTB-XL 12-Lead ECG project."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "ptb-xl"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

# Standard 12-lead ECG channel order in PTB-XL
LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
NUM_LEADS = 12

# Default sampling rate (PTB-XL provides 100 Hz and 500 Hz; 100 Hz -> 1000 samples for 10s)
DEFAULT_FS = 100
SIGNAL_DURATION_SEC = 10
SIGNAL_LENGTH = DEFAULT_FS * SIGNAL_DURATION_SEC  # 1000 samples at 100 Hz

# 5 PTB-XL diagnostic superclasses
SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]
SUPERCLASS_DESCRIPTIONS = {
    "NORM": "Normal ECG",
    "MI": "Myocardial Infarction",
    "STTC": "ST/T Change",
    "CD": "Conduction Disturbance",
    "HYP": "Hypertrophy",
}
NUM_CLASSES = len(SUPERCLASSES)

# PTB-XL official stratified folds (patient-disjoint)
TRAIN_FOLDS = tuple(range(1, 9))  # Folds 1-8
VAL_FOLDS = (9,)                  # Fold 9
TEST_FOLDS = (10,)                # Fold 10

# PhysioNet PTB-XL v1.0.3 URLs
PTBXL_PHYSIONET_URL = "https://physionet.org/files/ptb-xl/1.0.3/"
PTBXL_WFDB_DB = "ptb-xl/1.0.3"

# Preprocessing defaults
BANDPASS_LOW_HZ = 0.5
BANDPASS_HIGH_HZ = 40.0
BANDPASS_ORDER = 4

# Random seed for reproducibility
RANDOM_SEED = 42
