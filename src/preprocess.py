"""Download PhysioNet motor imagery data, filter, epoch, and save as .npz."""
import argparse
import mne
import numpy as np
from mne.datasets import eegbci
from mne.io import concatenate_raws, read_raw_edf

from src import config

mne.set_log_level("WARNING")


def load_subject(subject: int):
    files = eegbci.load_data(subject, runs=config.RUNS, path=str(config.RAW_DIR))
    raw = concatenate_raws([read_raw_edf(f, preload=True) for f in files])
    eegbci.standardize(raw)  # clean channel names (e.g. 'C3..' -> 'C3')
    raw.set_montage(mne.channels.make_standard_montage("standard_1005"))
    raw.filter(config.L_FREQ, config.H_FREQ, fir_design="firwin", skip_by_annotation="edge")
    return raw


def make_epochs(raw):
    # T1 = left fist, T2 = right fist in runs 4, 8, 12
    events, event_id = mne.events_from_annotations(raw, event_id=dict(T1=0, T2=1))
    epochs = mne.Epochs(
        raw, events, event_id, config.TMIN, config.TMAX,
        baseline=None, preload=True, picks="eeg",
    )
    return epochs


def main(subjects):
    config.PROC_DIR.mkdir(parents=True, exist_ok=True)
    for s in subjects:
        raw = load_subject(s)
        epochs = make_epochs(raw)
        X = epochs.get_data()            # (n_trials, n_channels, n_times)
        y = epochs.events[:, 2]          # 0 = left, 1 = right
        out = config.PROC_DIR / f"S{s:03d}.npz"
        np.savez_compressed(out, X=X, y=y, subject=s, ch_names=np.array(epochs.ch_names),
                            sfreq=epochs.info["sfreq"])
        print(f"Subject {s}: X={X.shape}, left={(y == 0).sum()}, right={(y == 1).sum()} -> {out.name}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--subjects", type=int, nargs="+", default=None,
                   help="list of subjects, e.g. --subjects 1 2 3")
    p.add_argument("--range", type=int, nargs=2, metavar=("FIRST", "LAST"),
                   help="all subjects from FIRST to LAST, e.g. --range 1 50")
    args = p.parse_args()
    if args.range:
        subjects = [s for s in range(args.range[0], args.range[1] + 1)
                    if s not in config.EXCLUDED_SUBJECTS]
    else:
        subjects = args.subjects or [1]
    main(subjects)
