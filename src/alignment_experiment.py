"""Euclidean Alignment (EA) experiment.

For every subject, trials are whitened by that subject's mean spatial covariance:
    R = mean_i (X_i X_i^T / T),   X_i' = R^(-1/2) X_i
so that every subject's average covariance becomes the identity. This reduces the
between-subject shift in the data (He & Wu, 2020).

IMPORTANT (state this in Methods): R is computed from the subject's trials WITHOUT labels,
so for the test subject it uses that subject's unlabeled trials. No labels of the test
subject are used. This is a transductive, label-free adaptation, not strict zero-shot.

We compare LOSO accuracy with and without EA for CSP+LDA and Riemann+LogReg.
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src import config
from src.baseline_csp_lda import load_all, make_model as make_csp
from src.baseline_riemann import make_model as make_riem


def align(X):
    """X: (n_trials, n_channels, n_times) of ONE subject -> aligned copy."""
    covs = np.einsum("nct,ndt->ncd", X, X) / X.shape[2]
    R = covs.mean(axis=0)
    w, V = np.linalg.eigh(R)
    R_inv_sqrt = (V / np.sqrt(np.maximum(w, 1e-20))) @ V.T
    return np.einsum("cd,ndt->nct", R_inv_sqrt, X)


def loso(model_fn, X, y, groups):
    out = {}
    for s in np.unique(groups):
        te = groups == s
        out[s] = model_fn().fit(X[~te], y[~te]).score(X[te], y[te])
    return out


if __name__ == "__main__":
    X, y, groups = load_all()
    X = X.astype(np.float64)
    Xa = np.empty_like(X)
    for s in np.unique(groups):
        m = groups == s
        Xa[m] = align(X[m])
    print(f"Data: {X.shape}, subjects: {len(np.unique(groups))}\n")

    results = {}
    for name, fn in (("csp", make_csp), ("riem", make_riem)):
        for tag, data in (("raw", X), ("ea", Xa)):
            print(f"Running {name} / {tag} ...")
            results[f"{name}_{tag}"] = loso(fn, data, y, groups)

    df = pd.DataFrame(results)
    df.index.name = "subject"
    out = config.ROOT / "results"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "ea_results.csv")

    print("\n=== LOSO accuracy, without vs with Euclidean Alignment ===")
    for name, label in (("csp", "CSP+LDA"), ("riem", "Riemann+LogReg")):
        a, b = df[f"{name}_raw"], df[f"{name}_ea"]
        _, p = wilcoxon(b, a)
        print(f"{label}: raw {a.mean():.3f} +/- {a.std():.3f}  ->  EA {b.mean():.3f} +/- {b.std():.3f}"
              f"   (Wilcoxon p = {p:.4f}, improved in {(b > a).sum()}/{len(a)} subjects)")
