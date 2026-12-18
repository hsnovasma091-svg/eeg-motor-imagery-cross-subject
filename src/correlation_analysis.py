"""Does a clearer neurophysiological signal predict better decoding?

Correlates each subject's C3/C4 lateralization effect (results/lateralization.csv, expected positive)
with that subject's LOSO accuracy for every decoder. Spearman rank correlation, Holm-corrected.
Run AFTER interpret.py, alignment_experiment.py and the EEGNet runs.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src import config

R = config.RESULTS_DIR
FIG = R / "figures"
FIG.mkdir(parents=True, exist_ok=True)


def holm(pvals):
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adj[idx] = min(1.0, running)
    return adj


lat = pd.read_csv(R / "lateralization.csv").set_index("subject")
acc = pd.read_csv(R / "ea_results.csv", index_col="subject")   # csp_raw, csp_ea, riem_raw, riem_ea
for name, stem in (("eegnet_raw", "eegnet_results"), ("eegnet_ea", "eegnet_results_ea")):
    # average over all seeds (seed 42 = <stem>.csv, others = <stem>_seedN.csv)
    files = sorted(R.glob(f"{stem}.csv")) + sorted(R.glob(f"{stem}_seed*.csv"))
    if files:
        seeds = [pd.read_csv(f).set_index("subject")["loso_acc"] for f in files]
        acc[name] = pd.concat(seeds, axis=1).mean(axis=1)
        print(f"{name}: mean over {len(files)} seed(s)")
df = acc.join(lat, how="inner")
print(f"Subjects: {len(df)}\n")

rows = []
for a in acc.columns:
    for band in lat.columns:
        rho, p = spearmanr(df[band], df[a])
        rows.append({"decoder": a, "band": band, "rho": rho, "p": p})
res = pd.DataFrame(rows)
res["p_holm"] = holm(res["p"])
res.to_csv(R / "correlation_results.csv", index=False)
print(res.round(4).to_string(index=False))
print(f"\n{(res.p_holm < 0.05).sum()} of {len(res)} correlations significant after Holm correction.")

ycol = "eegnet_ea" if "eegnet_ea" in df else "csp_ea"
fig, axes = plt.subplots(1, len(lat.columns), figsize=(10, 4), sharey=True)
for ax, band in zip(np.atleast_1d(axes), lat.columns):
    rho, p = spearmanr(df[band], df[ycol])
    ax.scatter(df[band], df[ycol], s=18, alpha=0.7)
    ax.axhline(0.5, color="gray", ls="--", lw=1)
    ax.set_xlabel(f"Lateralization effect, {band}")
    ax.set_title(f"rho = {rho:.2f}, p = {p:.3f}")
np.atleast_1d(axes)[0].set_ylabel(f"LOSO accuracy ({ycol})")
fig.tight_layout()
fig.savefig(FIG / "lateralization_vs_accuracy.png", dpi=200)
print(f"\nSaved figure: {FIG / 'lateralization_vs_accuracy.png'}")
