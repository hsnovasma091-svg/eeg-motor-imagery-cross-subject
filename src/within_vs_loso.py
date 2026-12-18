"""Is a decoder trained on OTHER subjects (LOSO + EA) better than one trained on the subject's own data?

Within-subject accuracy uses 5-fold CV on about 45 trials, so each model only sees about 36 trials.
Run AFTER baseline_csp_lda.py, baseline_riemann.py and alignment_experiment.py:
    python -m src.within_vs_loso
"""
import pandas as pd
from scipy.stats import wilcoxon

from src import config

R = config.RESULTS_DIR
ea = pd.read_csv(R / "ea_results.csv", index_col="subject")

rows = []
for label, fn, col in (("CSP+LDA", "csp_lda_results.csv", "csp_ea"),
                       ("Riemann", "riemann_results.csv", "riem_ea")):
    within = pd.read_csv(R / fn, index_col="subject")["within_acc"]
    d = pd.concat([within, ea[col]], axis=1, join="inner")
    w, l = d.iloc[:, 0], d.iloc[:, 1]
    p = wilcoxon(l, w).pvalue
    rows.append({"decoder": label, "within": w.mean(), "loso_ea": l.mean(), "p": p,
                 "loso_ea_better": int((l > w).sum()), "n": len(d)})
    print(f"{label}: within-subject {w.mean():.3f} +/- {w.std():.3f}  vs  "
          f"LOSO+EA {l.mean():.3f} +/- {l.std():.3f}   "
          f"(Wilcoxon p = {p:.4f}, LOSO+EA higher in {(l > w).sum()}/{len(d)} subjects)")

pd.DataFrame(rows).to_csv(R / "within_vs_loso.csv", index=False)
