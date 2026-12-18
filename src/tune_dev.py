"""Choose the settings on the DEV subjects (51-109), never on the test subjects (1-50).

Compares time windows and channel sets with CSP+LDA LOSO on the dev subjects only.
With --eegnet it also compares the number of EEGNet training epochs (slow, hours on a CPU).
Write the best settings into config.py BY HAND, then run all experiments on subjects 1-50 once.

    python -m src.tune_dev
    python -m src.tune_dev --eegnet
"""
import argparse

import mne
import numpy as np
import pandas as pd

from src import config
from src.alignment_experiment import align
from src.baseline_csp_lda import make_model
from src.preprocess import load_subject

mne.set_log_level("WARNING")

WINDOWS = [(0.0, 4.0), (0.5, 3.5), (0.5, 2.5), (1.0, 4.0)]
CHANNEL_SETS = {"17 motor": config.MOTOR_CHANNELS, "all 64": None}
EEGNET_EPOCHS = [20, 30, 50]


def load_dev():
    """Epochs from 0 to 4 s for every dev subject, all EEG channels."""
    Xs, ys, groups, names = [], [], [], None
    for s in config.DEV_SUBJECTS:
        raw = load_subject(s)
        events, _ = mne.events_from_annotations(raw, event_id=dict(T1=0, T2=1))
        ep = mne.Epochs(raw, events, dict(T1=0, T2=1), 0.0, 4.0,
                        baseline=None, preload=True, picks="eeg")
        Xs.append(ep.get_data())
        ys.append(ep.events[:, 2])
        groups.append(np.full(len(ep), s))
        names, sfreq = ep.ch_names, ep.info["sfreq"]
        print(f"dev subject {s}: {len(ep)} trials")
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(groups), names, sfreq


def select(X, names, sfreq, window, channels):
    a, b = int(round(window[0] * sfreq)), int(round(window[1] * sfreq)) + 1
    X = X[:, :, a:b]
    if channels is not None:
        X = X[:, [names.index(c) for c in channels], :]
    return X


def loso_mean(fit_score, X, y, groups):
    accs = []
    for s in np.unique(groups):
        te = groups == s
        accs.append(fit_score(X[~te], y[~te], X[te], y[te]))
    return float(np.mean(accs))


def ea_per_subject(X, groups):
    X = X.astype(np.float64).copy()
    for s in np.unique(groups):
        m = groups == s
        X[m] = align(X[m])
    return X


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--eegnet", action="store_true", help="also compare EEGNet epoch counts (slow)")
    args = p.parse_args()

    X, y, groups, names, sfreq = load_dev()
    print(f"\nDev data: {X.shape}, {len(np.unique(groups))} subjects\n")

    def csp(Xtr, ytr, Xte, yte):
        return make_model().fit(Xtr, ytr).score(Xte, yte)

    rows = []
    for window in WINDOWS:
        for ch_label, chans in CHANNEL_SETS.items():
            Xs = select(X, names, sfreq, window, chans)
            for ea_label, data in (("raw", Xs), ("EA", ea_per_subject(Xs, groups))):
                acc = loso_mean(csp, data, y, groups)
                rows.append({"window": f"{window[0]}-{window[1]} s", "channels": ch_label,
                             "alignment": ea_label, "csp_lda_loso": acc})
                print(f"{window} {ch_label:8s} {ea_label:3s}: CSP+LDA LOSO = {acc:.3f}")

    res = pd.DataFrame(rows).sort_values("csp_lda_loso", ascending=False)
    config.RESULTS_DIR.mkdir(exist_ok=True)
    res.to_csv(config.RESULTS_DIR / "dev_tuning.csv", index=False)
    print("\n=== Best settings on DEV subjects ===")
    print(res.head(5).to_string(index=False))

    if args.eegnet:
        from src.eegnet_loso import run_fold
        best = res.iloc[0]
        w = tuple(float(v) for v in best["window"].replace(" s", "").split("-"))
        Xs = ea_per_subject(select(X, names, sfreq, w, CHANNEL_SETS[best["channels"]]), groups)
        erows = []
        for n_ep in EEGNET_EPOCHS:
            acc = loso_mean(lambda a, b, c, d: run_fold(a, b, c, d, n_ep, config.SEED), Xs, y, groups)
            erows.append({"eegnet_epochs": n_ep, "eegnet_ea_loso": acc})
            print(f"EEGNet+EA, {n_ep} epochs: LOSO = {acc:.3f}")
        pd.DataFrame(erows).to_csv(config.RESULTS_DIR / "dev_tuning_eegnet.csv", index=False)
