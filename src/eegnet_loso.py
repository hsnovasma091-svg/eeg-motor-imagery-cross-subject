"""EEGNet with Leave-One-Subject-Out evaluation (same protocol as the classical baselines).

Use --ea to apply Euclidean Alignment per subject first (label-free adaptation, see alignment_experiment.py).

The model never sees the test subject during training. Number of epochs is fixed in advance
(no early stopping on the test subject), and normalization statistics come from the training fold only.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import wilcoxon

from src import config
from src.baseline_csp_lda import load_all


class EEGNet(nn.Module):
    """EEGNet-8,2 (Lawhern et al., 2018)."""

    def __init__(self, n_ch, n_times, n_classes=2, F1=8, D=2, F2=16, k=64, drop=0.5):
        super().__init__()
        self.block1 = nn.Sequential(
            nn.Conv2d(1, F1, (1, k), padding="same", bias=False),
            nn.BatchNorm2d(F1),
            nn.Conv2d(F1, F1 * D, (n_ch, 1), groups=F1, bias=False),
            nn.BatchNorm2d(F1 * D), nn.ELU(), nn.AvgPool2d((1, 4)), nn.Dropout(drop),
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(F1 * D, F1 * D, (1, 16), groups=F1 * D, padding="same", bias=False),
            nn.Conv2d(F1 * D, F2, 1, bias=False),
            nn.BatchNorm2d(F2), nn.ELU(), nn.AvgPool2d((1, 8)), nn.Dropout(drop),
        )
        self.eval()
        with torch.no_grad():
            n_feat = self.block2(self.block1(torch.zeros(1, 1, n_ch, n_times))).numel()
        self.fc = nn.Linear(n_feat, n_classes)

    def forward(self, x):
        return self.fc(self.block2(self.block1(x)).flatten(1))


def run_fold(Xtr, ytr, Xte, yte, epochs, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    # Channel-wise standardization using TRAINING data only
    mu = Xtr.mean(axis=(0, 2), keepdims=True)
    sd = Xtr.std(axis=(0, 2), keepdims=True) + 1e-12
    Xtr_t = torch.tensor((Xtr - mu) / sd, dtype=torch.float32).unsqueeze(1)
    Xte_t = torch.tensor((Xte - mu) / sd, dtype=torch.float32).unsqueeze(1)
    ytr_t = torch.tensor(ytr, dtype=torch.long)
    yte_t = torch.tensor(yte, dtype=torch.long)

    model = EEGNet(Xtr.shape[1], Xtr.shape[2])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    n = len(Xtr_t)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, 64):
            idx = perm[i:i + 64]
            if len(idx) < 2:
                continue
            opt.zero_grad()
            loss_fn(model(Xtr_t[idx]), ytr_t[idx]).backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        pred = model(Xte_t).argmax(1)
    return (pred == yte_t).float().mean().item()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--max-folds", type=int, default=None, help="only test the first N subjects (quick test)")
    p.add_argument("--seed", type=int, default=config.SEED)
    p.add_argument("--ea", action="store_true", help="apply Euclidean Alignment per subject")
    args = p.parse_args()

    X, y, groups = load_all()
    if args.ea:
        from src.alignment_experiment import align
        X = X.astype(np.float64)
        for s in np.unique(groups):
            m = groups == s
            X[m] = align(X[m])
    subjects = np.unique(groups)
    if args.max_folds:
        subjects = subjects[:args.max_folds]
    print(f"Data: {X.shape}, test subjects: {len(subjects)}, epochs: {args.epochs}, EA: {args.ea}, seed: {args.seed}\n")

    rows, t0 = [], time.time()
    for s in subjects:
        te = groups == s
        acc = run_fold(X[~te], y[~te], X[te], y[te], args.epochs, args.seed)
        rows.append({"subject": s, "loso_acc": acc})
        print(f"S{s:03d} LOSO={acc:.3f}   ({time.time() - t0:.0f}s elapsed)")

    res = pd.DataFrame(rows)
    out_dir = config.ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    name = "eegnet_results" + ("_ea" if args.ea else "") + (f"_seed{args.seed}" if args.seed != config.SEED else "")
    name += "_quicktest.csv" if args.max_folds else ".csv"
    res.to_csv(out_dir / name, index=False)

    print(f"\n=== SUMMARY (EEGNet{' + EA' if args.ea else ''}, LOSO) ===")
    print(f"LOSO: {res.loso_acc.mean():.3f} +/- {res.loso_acc.std():.3f}")

    def compare(label, other_series):
        other = pd.DataFrame({"subject": other_series.index, "other": other_series.values}).merge(res, on="subject")
        try:
            _, pval = wilcoxon(other.loso_acc, other.other)
            print(f"EEGNet {other.loso_acc.mean():.3f} vs {label} {other.other.mean():.3f}, p = {pval:.4f}")
        except ValueError as e:
            print(f"{label}: test not possible ({e})")

    print("\n=== Wilcoxon signed-rank (LOSO, paired by subject) ===")
    if args.ea:
        ea_path = out_dir / "ea_results.csv"
        if ea_path.exists():
            ea = pd.read_csv(ea_path, index_col="subject")
            compare("CSP+LDA+EA", ea["csp_ea"])
            compare("Riemann+EA", ea["riem_ea"])
        raw_path = out_dir / "eegnet_results.csv"
        if raw_path.exists():
            raw = pd.read_csv(raw_path).set_index("subject")["loso_acc"]
            compare("EEGNet without EA", raw)
    else:
        for label, fn in (("CSP+LDA", "csp_lda_results.csv"), ("Riemann", "riemann_results.csv")):
            path = out_dir / fn
            if path.exists():
                compare(label, pd.read_csv(path).set_index("subject")["loso_acc"])
