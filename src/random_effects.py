"""Step 4, sensitivity analysis: random-effects average (DerSimonian and Laird) of every feature -> random_effects_summary.csv.

Uses only feature_effects.csv and the group sizes of table 2, so no person-level data are needed.
"""

import sys
import numpy as np, pandas as pd
from scipy.stats import norm
from effects import benjamini_hochberg

N = dict(
    pd=dict(ds002778=(15, 16), ds003490=(25, 25), ds004584=(100, 49), ds007526=(116, 28), Turku=(20, 20), TDBRAIN_PD=(25, 52)),
    ad=dict(ds004504=(36, 29), BrainLat=(35, 32), ADFSU=(80, 12), APAVA=(12, 11)),
    sz=dict(ASEEG=(51, 50), Racz=(38, 39), MSU=(45, 39)),
    dep=dict(TDBRAIN=(166, 179), ds003478=(46, 75), HUSM=(30, 28), MODMA=(24, 29), EDRA=(23, 24)),
)
F = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "feature_effects.csv", low_memory=False)
true = lambda s: s.astype(str) == "True"
R = []
for task, ds in N.items():
    T = F[F.task == task]
    G = T[["g_" + d for d in ds]].to_numpy(float).T
    n1, n0 = np.array(list(ds.values()), float).T[:, :, None]
    m = np.isfinite(G)
    g = np.where(m, G, 0)
    v = (n1 + n0) / (n1 * n0) + g**2 / (2 * (n1 + n0))
    k = m.sum(0)
    w = m / v
    s = w.sum(0)
    Q = (w * (g - (w * g).sum(0) / s) ** 2).sum(0)
    c = s - (w**2).sum(0) / s
    tau2 = np.clip((Q - (k - 1)) / np.where(c > 0, c, np.nan), 0, None)
    w = m / (v + tau2)
    p = np.where(k >= 2, 2 * norm.sf(np.abs((w * g).sum(0)) / np.sqrt(w.sum(0))), np.nan)
    random = benjamini_hochberg(p) < 0.05
    fixed = true(T.sig).to_numpy()
    candidate = fixed.copy()
    for a in ("persists_age_sex", "persists_eye", "persists_OFF"):
        if T[a].notna().any():
            candidate &= true(T[a]).to_numpy()
    R.append(dict(task=task, tested=int(T.p.notna().sum()), significant_fixed=int(fixed.sum()), significant_random=int(random.sum()),
                  candidates=int(candidate.sum()), candidates_significant_random=int((candidate & random).sum())))
R = pd.DataFrame(R)
R.to_csv("random_effects_summary.csv", index=False)
print(R.to_string(index=False))
