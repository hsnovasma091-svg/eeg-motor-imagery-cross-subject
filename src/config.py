from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROC_DIR = ROOT / "data" / "processed"

# PhysioNet EEGMMIDB: runs 4, 8, 12 = imagined left/right fist
RUNS = [4, 8, 12]
L_FREQ, H_FREQ = 8.0, 30.0       # mu + beta band
TMIN, TMAX = 0.5, 3.5            # seconds after cue
SEED = 42
USE_MOTOR_ONLY = True
MOTOR_CHANNELS = ["FC3", "FC1", "FCz", "FC2", "FC4",
                  "C5", "C3", "C1", "Cz", "C2", "C4", "C6",
                  "CP3", "CP1", "CPz", "CP2", "CP4"]