"""Riemannian baseline: covariance -> tangent space -> logistic regression.
Same protocol as CSP+LDA (within-subject 5-fold CV and LOSO), plus a paired Wilcoxon test."""
import numpy as np
import pandas as pd
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

from src import config
from src.baseline_csp_lda import load_all


def make_model():
    return make_pipeline(
        Covariances(estimator="oas"),
        TangentSpace(metric="riemann"),
        LogisticRegression(max_iter=1000),
    )


if __name__ == "__main__":
    X, y, groups = load_all()
    print(f"Data: {X.shape}, subjects: {len(np.unique(groups))}\n")

    rows = []
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.SEED)
    for s in np.unique(groups):
        m = groups == s
        within = cross_val_score(make_model(), X[m], y[m], cv=cv, scoring="accuracy").mean()
        loso = make_model().fit(X[~m], y[~m]).score(X[m], y[m])
        rows.append({"subject": s, "within_acc": within, "loso_acc": loso})
        print(f"S{s:03d} within={within:.3f}  LOSO={loso:.3f}")

    res = pd.DataFrame(rows)
    out_dir = config.ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    res.to_csv(out_dir / "riemann_results.csv", index=False)

    print("\n=== SUMMARY (Riemann + LogReg) ===")
    print(f"Within-subject: {res.within_acc.mean():.3f} +/- {res.within_acc.std():.3f}")
    print(f"LOSO:           {res.loso_acc.mean():.3f} +/- {res.loso_acc.std():.3f}")

    csp_path = out_dir / "csp_lda_results.csv"
    if csp_path.exists():
        csp = pd.read_csv(csp_path).merge(res, on="subject", suffixes=("_csp", "_riem"))
        print("\n=== Wilcoxon signed-rank (paired by subject) ===")
        for col in ("within_acc", "loso_acc"):
            a, b = csp[f"{col}_riem"], csp[f"{col}_csp"]
            stat, p = wilcoxon(a, b)
            print(f"{col}: Riemann {a.mean():.3f} vs CSP {b.mean():.3f}, p = {p:.4f}")
    else:
        print("\n(csp_lda_results.csv not found, skipping Wilcoxon test)")
