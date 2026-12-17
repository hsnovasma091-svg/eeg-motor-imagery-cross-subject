"""Combine EEGNet LOSO results over random seeds and compare with the classical models.

Accuracy is averaged over seeds within each subject first, so every test uses
one value per subject. P-values are Holm-corrected over the comparisons shown.

Run from the eeg-bci folder:
    python -m src.final_comparison
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

RESULTS = Path(__file__).resolve().parents[1] / "results"
DEFAULT_SEED = 42
ACC_NAMES = ["loso_acc", "loso", "acc", "accuracy", "loso_accuracy", "test_acc"]


def read_csv(path):
    """Read a result file and index it by integer subject number."""
    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    sub = next((c for c in df.columns if c.startswith("subj")), None)
    if sub is None:
        sys.exit(f"{path.name}: no subject column. Columns: {list(df.columns)}")
    df.index = [int(re.sub(r"\D", "", str(s))) for s in df[sub].astype(str)]
    if df.index.has_duplicates:
        sys.exit(f"{path.name}: repeated subjects. Columns: {list(df.columns)}")
    return df.drop(columns=sub)


def accuracy(path):
    df = read_csv(path)
    for name in ACC_NAMES:
        if name in df.columns:
            return df[name].astype(float)
    sys.exit(f"{path.name}: no accuracy column found. Columns: {list(df.columns)}")


def load_seeds(stem):
    """Return a subjects x seeds table for results/<stem>.csv and <stem>_seedN.csv."""
    cols = {}
    if (RESULTS / f"{stem}.csv").exists():
        cols[DEFAULT_SEED] = accuracy(RESULTS / f"{stem}.csv")
    for f in sorted(RESULTS.glob(f"{stem}_seed*.csv")):
        m = re.fullmatch(re.escape(stem) + r"_seed(\d+)", f.stem)
        if m:
            cols[int(m.group(1))] = accuracy(f)
    return pd.DataFrame(cols)


def report_seeds(label, table):
    print(f"\n=== {label} ===")
    for seed in table.columns:
        a = table[seed].dropna()
        print(f"seed {seed:>3}: {a.mean():.3f} +/- {a.std(ddof=0):.3f}  ({len(a)} subjects)")
    seeds = list(table.columns)
    for i, a in enumerate(seeds):
        for b in seeds[i + 1:]:
            if np.allclose(table[a], table[b], equal_nan=True):
                sys.exit(f"STOP: seed {a} and seed {b} are identical for every subject, "
                         "so one of them is a repeat of the same run.")
    if table.isna().any().any():
        sys.exit("STOP: the seed files do not cover the same subjects. "
                 "Re-run the incomplete seed without --max-folds.")
    mean = table.mean(axis=1)
    print(f"Mean over {len(seeds)} seed(s): {mean.mean():.3f} +/- {mean.std(ddof=0):.3f} "
          "(SD across subjects)")
    if len(seeds) > 1:
        print(f"SD of the seed means: {table.mean().std(ddof=1):.3f}")
    return mean


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty_like(p)
    out[order] = np.minimum(adj, 1.0)
    return out


def main():
    ea = load_seeds("eegnet_results_ea")
    raw = load_seeds("eegnet_results")
    if ea.empty:
        sys.exit(f"No eegnet_results_ea*.csv files in {RESULTS}")
    ea_mean = report_seeds("EEGNet + EA, LOSO", ea)

    others = {}
    path = RESULTS / "ea_results.csv"
    if path.exists():
        cls = read_csv(path)
        for prefix, label in [("csp", "CSP+LDA+EA"), ("riem", "Riemann+EA")]:
            hits = [c for c in cls.columns
                    if c.startswith(prefix) and "ea" in re.split(r"[^a-z]+", c)]
            if len(hits) == 1:
                others[label] = cls[hits[0]].astype(float)
            else:
                print(f"WARNING: no clear {label} column in ea_results.csv. "
                      f"Columns: {list(cls.columns)}")
    else:
        print("WARNING: ea_results.csv not found")
    if not raw.empty:
        others["EEGNet without EA"] = report_seeds("EEGNet without EA, LOSO", raw)
    if not others:
        sys.exit("Nothing to compare with.")

    rows = []
    for label, other in others.items():
        d = pd.concat([ea_mean, other], axis=1, join="inner").dropna()
        x, y = d.iloc[:, 0], d.iloc[:, 1]
        rows.append([label, len(d), x.mean(), y.mean(), int((x > y).sum()), wilcoxon(x, y).pvalue])
    adjusted = holm([r[-1] for r in rows])

    print("\n=== EEGNet+EA (seed mean) vs others: Wilcoxon, paired by subject ===")
    for (label, n, mx, my, better, p), ph in zip(rows, adjusted):
        print(f"EEGNet+EA {mx:.3f} vs {label} {my:.3f}: p = {p:.4f}, Holm p = {ph:.4f}, "
              f"EEGNet+EA higher in {better}/{n}")
    if not raw.empty and set(raw.columns) != set(ea.columns):
        print(f"\nNOTE: EEGNet without EA uses seeds {list(raw.columns)}, "
              f"EEGNet+EA uses {list(ea.columns)}. State this in the report.")


if __name__ == "__main__":
    main()
