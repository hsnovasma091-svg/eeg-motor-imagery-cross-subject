"""Sanity check: verify all processed subjects look right."""
import numpy as np
from src import config

files = sorted(config.PROC_DIR.glob("S*.npz"))
print(f"{len(files)} subjects found\n")

shapes = set()
for f in files:
    d = np.load(f)
    X, y = d["X"], d["y"]
    shapes.add(X.shape[1:])
    print(f"{f.stem}: trials={X.shape[0]}, left={(y == 0).sum()}, right={(y == 1).sum()}, "
          f"mean amplitude={X.mean():.2e}, NaN={np.isnan(X).any()}")

print("\nUnique (channels, timepoints) shapes:", shapes)
print("OK" if len(shapes) == 1 else "WARNING: shapes differ between subjects!")
