import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Which dataset to use. Default is PhysioNet; set EEG_DATASET=bnci2014_001 for the second dataset.
DATASET = os.environ.get("EEG_DATASET", "physionet")
RAW_DIR = ROOT / "data" / "raw"
if DATASET == "physionet":
    PROC_DIR = ROOT / "data" / "processed"
    RESULTS_DIR = ROOT / "results"
else:
    PROC_DIR = ROOT / "data" / f"processed_{DATASET}"
    RESULTS_DIR = ROOT / f"results_{DATASET}"

# PhysioNet EEGMMIDB: runs 4, 8, 12 = imagined left/right fist
RUNS = [4, 8, 12]
L_FREQ, H_FREQ = 8.0, 30.0       # mu + beta band
TMIN, TMAX = 0.5, 3.5            # seconds after cue
SEED = 42
USE_MOTOR_ONLY = True
MOTOR_CHANNELS = ["FC3", "FC1", "FCz", "FC2", "FC4",
                  "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
                  "CP3", "CP1", "CPz", "CP2", "CP4"]

# Subjects 1-50 are the TEST set: they are only used once, with settings fixed in advance.
# Settings (time window, channels, EEGNet epochs) are chosen on the DEV subjects 51-109.
# Subjects 88, 89, 92, 100 and 104 are left out because their recordings differ
# (sampling rate or event annotations), as is common in the literature.
EXCLUDED_SUBJECTS = [88, 89, 92, 100, 104]
TEST_SUBJECTS = list(range(1, 51))
DEV_SUBJECTS = [s for s in range(51, 110) if s not in EXCLUDED_SUBJECTS]
