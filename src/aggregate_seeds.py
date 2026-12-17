import glob
import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def holm_bonferroni(p_values):
    """Apply Holm-Bonferroni correction to a list of p-values."""
    m = len(p_values)
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    corrected = [0.0] * m
    prev_adj = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        adj = min(1.0, p * (m - rank))
        adj = max(adj, prev_adj)
        corrected[orig_idx] = adj
        prev_adj = adj
    return corrected


def load_subject_accuracies(filepath):
    """Load subject-level accuracy series indexed by subject ID."""
    df = pd.read_csv(filepath)
    acc_col = None
    for col in ["accuracy", "acc", "loso_acc", "score"]:
        if col in df.columns:
            acc_col = col
            break
    if acc_col is None:
        return None

    subj_col = None
    for col in ["subject", "subject_id", "subj", "id"]:
        if col in df.columns:
            subj_col = col
            break

    if subj_col is not None:
        # Filter out summary rows (like 'mean' or 'std') if any exist
        df = df[pd.to_numeric(df[subj_col], errors="coerce").notna()].copy()
        df[subj_col] = df[subj_col].astype(int)
        df = df.sort_values(subj_col)
        return pd.Series(df[acc_col].astype(float).values, index=df[subj_col].values)

    return pd.Series(df[acc_col].astype(float).values)


def main():
    results_dir = "results"

    # 1. Load EEGNet + EA seed files (keep only valid 50-subject runs)
    ea_files = sorted(glob.glob(os.path.join(results_dir, "eegnet_results_ea*.csv")))
    if not ea_files:
        print("No eegnet_results_ea*.csv files found in results/.")
        return

    print("=== INDIVIDUAL EEGNet + EA SEEDS ===")
    ea_series_list = []
    for f in ea_files:
        s = load_subject_accuracies(f)
        if s is None or len(s) < 10:
            print(f"  [SKIPPED] {os.path.basename(f)} (not a full subject-level file, rows={0 if s is None else len(s)})")
            continue
        ea_series_list.append(s)
        print(f"  {os.path.basename(f)}: {s.mean():.3f} +/- {s.std():.3f} (n={len(s)})")

    if not ea_series_list:
        print("No valid subject-level EEGNet + EA files found.")
        return

    # Align by subject index and compute mean across seeds
    ea_df = pd.concat(ea_series_list, axis=1)
    eegnet_ea_mean = ea_df.mean(axis=1)

    print(f"\n=== AGGREGATED EEGNet + EA ({len(ea_series_list)} seeds) ===")
    print(f"  Mean LOSO Accuracy: {eegnet_ea_mean.mean():.3f} +/- {eegnet_ea_mean.std():.3f} (n={len(eegnet_ea_mean)})")

    # 2. Load EEGNet without EA
    no_ea_files = sorted(
        f for f in glob.glob(os.path.join(results_dir, "eegnet_results*.csv"))
        if "_ea" not in os.path.basename(f)
    )
    eegnet_no_ea_mean = None
    no_ea_series_list = []
    for f in no_ea_files:
        s = load_subject_accuracies(f)
        if s is not None and len(s) == len(eegnet_ea_mean):
            no_ea_series_list.append(s)

    if no_ea_series_list:
        eegnet_no_ea_mean = pd.concat(no_ea_series_list, axis=1).mean(axis=1)
        print(f"\n=== EEGNet without EA ({len(no_ea_series_list)} seed(s)) ===")
        print(f"  Mean LOSO Accuracy: {eegnet_no_ea_mean.mean():.3f} +/- {eegnet_no_ea_mean.std():.3f}")

    # 3. Load baseline models (CSP+LDA+EA and Riemann+EA)
    baselines = {}
    for name, patterns in [
        ("CSP+LDA+EA", ["*csp*ea*.csv", "*lda*ea*.csv"]),
        ("Riemann+EA", ["*riemann*ea*.csv"]),
    ]:
        for pat in patterns:
            matches = sorted(glob.glob(os.path.join(results_dir, pat)))
            for m in matches:
                s = load_subject_accuracies(m)
                if s is not None and len(s) == len(eegnet_ea_mean):
                    baselines[name] = s
                    break
            if name in baselines:
                break

    # 4. Pairwise Wilcoxon signed-rank tests + Holm-Bonferroni correction
    comparisons = []
    if "CSP+LDA+EA" in baselines:
        comparisons.append(("EEGNet+EA vs CSP+LDA+EA", eegnet_ea_mean, baselines["CSP+LDA+EA"]))
    if "Riemann+EA" in baselines:
        comparisons.append(("EEGNet+EA vs Riemann+EA", eegnet_ea_mean, baselines["Riemann+EA"]))
    if eegnet_no_ea_mean is not None:
        comparisons.append(("EEGNet+EA vs EEGNet (no EA)", eegnet_ea_mean, eegnet_no_ea_mean))

    if comparisons:
        raw_p = []
        stats = []
        for label, a, b in comparisons:
            # Align subjects safely
            aligned = pd.concat([a, b], axis=1).dropna()
            stat, p = wilcoxon(aligned.iloc[:, 0], aligned.iloc[:, 1])
            raw_p.append(p)
            stats.append((label, aligned.iloc[:, 0].mean(), aligned.iloc[:, 1].mean(), p))

        adj_p = holm_bonferroni(raw_p)
        print("\n=== WILCOXON SIGNED-RANK + HOLM-BONFERRONI ===")
        for (label, m1, m2, p_raw), p_adj in zip(stats, adj_p):
            sig = "SIGNIFICANT" if p_adj < 0.05 else "not significant"
            print(f"  {label}: {m1:.3f} vs {m2:.3f} | raw p = {p_raw:.4f} | Holm p = {p_adj:.4f} ({sig})")


if __name__ == "__main__":
    main()