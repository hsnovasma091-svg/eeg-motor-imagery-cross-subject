"""Baseline: CSP + LDA, within-subject CV and Leave-One-Subject-Out (LOSO)."""
import numpy as np
import pandas as pd
from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import StratifiedKFold, LeaveOneGroupOut, cross_val_score
from sklearn.pipeline import make_pipeline

from src import config



def load_all(subjects=None):
    """Load processed subjects. By default the TEST subjects (1-50) on PhysioNet,
    and every processed subject on any other dataset."""
    if subjects is None and config.DATASET == "physionet":
        subjects = config.TEST_SUBJECTS
    Xs, ys, groups = [], [], []
    for f in sorted(config.PROC_DIR.glob("S*.npz")):
        d = np.load(f)
        if subjects is not None and int(d["subject"]) not in subjects:
            continue
        X = d["X"]
        if config.USE_MOTOR_ONLY:
            names = list(d["ch_names"])
            idx = [names.index(c) for c in config.MOTOR_CHANNELS]
            X = X[:, idx, :]
        Xs.append(X)
        ys.append(d["y"])
        groups.append(np.full(len(d["y"]), int(d["subject"])))
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(groups)

def make_model():
    # CSP is fitted inside the pipeline, so it only ever sees the training fold (no leakage)
    return make_pipeline(
        CSP(n_components=6, reg="ledoit_wolf", log=True),
        LinearDiscriminantAnalysis(),
    )


def within_subject(X, y, groups):
    rows = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.SEED)
    for s in np.unique(groups):
        m = groups == s
        acc = cross_val_score(make_model(), X[m], y[m], cv=cv, scoring="accuracy").mean()
        rows.append({"subject": s, "within_acc": acc})
        print(f"S{s:03d} within-subject: {acc:.3f}")
    return pd.DataFrame(rows)


def loso(X, y, groups):
    rows = []
    for s in np.unique(groups):
        test = groups == s
        model = make_model().fit(X[~test], y[~test])
        acc = model.score(X[test], y[test])
        rows.append({"subject": s, "loso_acc": acc})
        print(f"S{s:03d} LOSO: {acc:.3f}")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    X, y, groups = load_all()
    print(f"Data: {X.shape}, subjects: {len(np.unique(groups))}\n")

    print("--- Within-subject (5-fold CV) ---")
    w = within_subject(X, y, groups)
    print("\n--- LOSO (train on the other subjects, test on 1 unseen) ---")
    l = loso(X, y, groups)

    res = w.merge(l, on="subject")
    config.RESULTS_DIR.mkdir(exist_ok=True)
    res.to_csv(config.RESULTS_DIR / "csp_lda_results.csv", index=False)

    print("\n=== SUMMARY ===")
    print(f"Within-subject: {res.within_acc.mean():.3f} +/- {res.within_acc.std():.3f}")
    print(f"LOSO:           {res.loso_acc.mean():.3f} +/- {res.loso_acc.std():.3f}")
    print("Chance level: 0.500")
