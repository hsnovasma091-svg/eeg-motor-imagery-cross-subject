"""Second dataset: BCI Competition IV 2a (BNCI2014_001), left vs right hand imagery, 9 subjects.

Downloaded automatically by MOABB, resampled to 160 Hz (same as PhysioNet), filtered 8-30 Hz,
epoched 0.5-3.5 s after the cue, the same 17 motor channels. Saved in the same .npz format,
so every other script works unchanged when EEG_DATASET=bnci2014_001 is set.

    pip install moabb
    EEG_DATASET=bnci2014_001 python -m src.preprocess_moabb      (Windows: set EEG_DATASET=bnci2014_001)
"""
import numpy as np
from moabb.datasets import BNCI2014_001
from moabb.paradigms import LeftRightImagery

from src import config

if __name__ == "__main__":
    if config.DATASET != "bnci2014_001":
        raise SystemExit("Set EEG_DATASET=bnci2014_001 first, so the files go to their own folder.")

    dataset = BNCI2014_001()
    paradigm = LeftRightImagery(fmin=config.L_FREQ, fmax=config.H_FREQ,
                                tmin=config.TMIN, tmax=config.TMAX,
                                channels=config.MOTOR_CHANNELS, resample=160)
    config.PROC_DIR.mkdir(parents=True, exist_ok=True)

    for s in dataset.subject_list:
        epochs, labels, meta = paradigm.get_data(dataset, subjects=[s], return_epochs=True)
        X = epochs.get_data()
        y = (np.asarray(labels) == "right_hand").astype(int)   # 0 = left, 1 = right
        np.savez_compressed(config.PROC_DIR / f"S{s:03d}.npz", X=X, y=y, subject=s,
                            ch_names=np.array(epochs.ch_names), sfreq=epochs.info["sfreq"])
        print(f"Subject {s}: X={X.shape}, left={(y == 0).sum()}, right={(y == 1).sum()}")
