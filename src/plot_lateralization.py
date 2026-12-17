"""Figure 1: lateralization scores per subject.

Run: python -m src.plot_lateralization
"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS = Path(__file__).resolve().parents[1] / "results"
d = pd.read_csv(RESULTS / "lateralization.csv")
ink, mut = "#222222", "#666666"
plt.rcParams.update(
    {
        "font.size": 11,
        "text.color": ink,
        "axes.labelcolor": ink,
        "xtick.color": mut,
        "ytick.color": ink,
    }
)
f, ax = plt.subplots(figsize=(8, 3.6))
r = np.random.default_rng(1)
for y, (c, n) in zip(
    [1, 0], [("mu (8-13 Hz)", "Mu\n8-13 Hz"), ("beta (13-30 Hz)", "Beta\n13-30 Hz")]
):
    x = d[c]
    q1, m, q3 = x.quantile([0.25, 0.5, 0.75])
    ax.scatter(
        x,
        y + r.uniform(-0.13, 0.13, 50),
        s=44,
        c="#2a78d6",
        alpha=0.75,
        ec="white",
        lw=1,
        zorder=3,
    )
    ax.plot([q1, q3], [y - 0.27] * 2, c=ink, lw=2, solid_capstyle="butt")
    ax.plot([m, m], [y - 0.32, y - 0.22], c=ink, lw=3)
    ax.text(q3 + 0.02, y - 0.27, f"median {m:.2f}", va="center", fontsize=9.5)
    ax.text(
        1.24,
        y + 0.27,
        f"{(x>0).sum()} of 50 above zero",
        ha="right",
        va="center",
        fontsize=10,
    )
ax.axvline(0, c=mut, lw=1, ls="--", zorder=1)
ax.set_yticks([1, 0], ["Mu\n8-13 Hz", "Beta\n13-30 Hz"])
ax.set_ylim(-0.5, 1.45)
ax.set_xlim(-0.22, 1.26)
ax.set_xlabel(
    "Lateralization score (log power units); positive = direction predicted by ERD"
)
ax.grid(axis="x", c="#e6e6e6", lw=0.8)
ax.set_axisbelow(True)
ax.tick_params(length=0)
for s in ["top", "right", "left"]:
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#cccccc")
f.tight_layout()
out = RESULTS / "figures" / "lateralization.png"
out.parent.mkdir(parents=True, exist_ok=True)
f.savefig(out, dpi=220, facecolor="white")
print("Saved", out)
