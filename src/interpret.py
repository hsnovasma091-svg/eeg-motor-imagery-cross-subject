"""Neurophysiological interpretation.

1) CSP spatial patterns (topographic maps) fitted on all subjects, 64 channels.
   Question: are the most discriminative patterns located over motor cortex (C3/C4 area)?
2) Lateralization of mu (8-13 Hz) and beta (13-30 Hz) power at C3 vs C4.
   Prediction from ERD/ERS theory: imagining the RIGHT hand lowers power over the LEFT
   motor cortex (C3), imagining the LEFT hand lowers power over the RIGHT motor cortex (C4).
   Lateralization index LI = log(P_C4) - log(P_C3).  Expected: LI(right trials) > LI(left trials).
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from mne.decoding import CSP
from scipy.signal import welch
from scipy.stats import wilcoxon

from src import config

mne.set_log_level("WARNING")
FIG_DIR = config.RESULTS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

BANDS = {"mu (8-13 Hz)": (8, 13), "beta (13-30 Hz)": (13, 30)}


def band_log_power(x, sfreq, fmin, fmax):
    """x: (n_trials, n_times) -> log mean PSD in [fmin, fmax]."""
    f, p = welch(x, fs=sfreq, nperseg=int(sfreq), axis=-1)
    m = (f >= fmin) & (f <= fmax)
    return np.log(p[:, m].mean(axis=-1))


def main():
    files = sorted(config.PROC_DIR.glob("S*.npz"))
    Xs, ys, rows = [], [], []
    ch_names = sfreq = None
    for f in files:
        d = np.load(f)
        if config.DATASET == "physionet" and int(d["subject"]) not in config.TEST_SUBJECTS:
            continue   # dev subjects are only used to choose settings
        X, y = d["X"], d["y"]
        ch_names, sfreq = list(d["ch_names"]), float(d["sfreq"])
        c3, c4 = ch_names.index("C3"), ch_names.index("C4")
        row = {"subject": int(d["subject"])}
        for name, (lo, hi) in BANDS.items():
            li = band_log_power(X[:, c4], sfreq, lo, hi) - band_log_power(X[:, c3], sfreq, lo, hi)
            row[name] = li[y == 1].mean() - li[y == 0].mean()   # expected > 0
        rows.append(row)
        Xs.append(X.astype(np.float32))
        ys.append(y)
    res = pd.DataFrame(rows)
    res.to_csv(config.RESULTS_DIR / "lateralization.csv", index=False)

    # ---- 2) lateralization statistics ----
    print("=== C3/C4 lateralization (right-hand minus left-hand imagery) ===")
    print("Expected sign: positive (contralateral ERD)\n")
    fig, ax = plt.subplots(figsize=(6, 4))
    for i, name in enumerate(BANDS):
        v = res[name].values
        stat, p = wilcoxon(v, alternative="greater")
        print(f"{name}: mean diff = {v.mean():.3f}, subjects with expected sign = "
              f"{(v > 0).sum()}/{len(v)}, Wilcoxon (one-sided) p = {p:.4f}")
        ax.boxplot(v, positions=[i], widths=0.5, showfliers=False)
        ax.scatter(np.full(len(v), i) + np.random.default_rng(0).normal(0, 0.05, len(v)), v, s=14, alpha=0.6)
    ax.axhline(0, color="gray", ls="--", lw=1)
    ax.set_xticks(range(len(BANDS)))
    ax.set_xticklabels(list(BANDS))
    ax.set_ylabel("LI(right) - LI(left),  LI = log P(C4) - log P(C3)")
    ax.set_title("Per-subject lateralization (positive = expected ERD pattern)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "lateralization.png", dpi=200)
    plt.close(fig)

    # ---- 1) CSP patterns ----
    X_all, y_all = np.concatenate(Xs), np.concatenate(ys)
    info = mne.create_info(ch_names, sfreq, "eeg")
    info.set_montage(mne.channels.make_standard_montage("standard_1005"), match_case=False)
    csp = CSP(n_components=6, reg="ledoit_wolf", log=True).fit(X_all, y_all)
    fig = csp.plot_patterns(info, components=list(range(6)), ch_type="eeg", size=2.2, show_names=True, show=False)
    fig.savefig(FIG_DIR / "csp_patterns.png", dpi=200)
    plt.close("all")
    print(f"\nSaved figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
