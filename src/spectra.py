"""Mean relative spectrum of patients and controls in every dataset (0.25 Hz resolution) -> spectra_groups.csv."""

import numpy as np, pandas as pd
from splits import *

L = load_persons()
f = np.fft.rfftfreq(1000, 1 / 250)
keep = f <= 50
band = (f[keep] >= 1) & (f[keep] <= 45)
window = np.hanning(1000)
R = []
for t in DATASETS:
    z = np.load(f"data_{t}.npz", allow_pickle=True)
    X, g = z["X"], z["g"]
    o = np.argsort(g, kind="stable")
    S = {}
    for b in np.split(o, np.flatnonzero(np.diff(g[o])) + 1):
        P = (np.abs(np.fft.rfft(X[b].astype("f4") * window, axis=-1)) ** 2).mean(0)[:, keep]
        S[g[b[0]]] = np.log10(P / P[:, band].sum(1, keepdims=True)).mean(0)
    T = L[(L.task == t) & (L.condition == "main")]
    for (d, y), q in T.groupby(["ds", "y"]):
        A = np.stack([S[i] for i in q.index if i in S])
        R += [(t, d, y, len(A), *r) for r in zip(f[keep], A.mean(0), A.std(0, ddof=1))]
pd.DataFrame(R, columns="task ds y n f mean sd".split()).round(4).to_csv("spectra_groups.csv", index=False)
