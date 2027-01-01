"""Number of significant features under four ways of averaging: random effects (article), fixed effects, and random effects with the
Hartung-Knapp interval, with and without the lower limit of one on its variance factor -> sensitivity_average.csv.
Also prints the summary features with both Hartung-Knapp intervals."""

import json, numpy as np, pandas as pd
from scipy.stats import t as student
from effects import *
from splits import DATASETS

L = pd.read_csv("persons.csv")
F = pd.read_csv("feature_effects.csv", low_memory=False)
L = L[(L.nw > 0) & (L.condition == "main")]


def hartung_knapp(G, V, lower_limit=True):
    a, se, k, *_ = pool_effects(G, V)
    m = np.isfinite(G)
    w = np.where(m, 1 / np.where(m, V, 1), 0)
    s = w.sum(0)
    g = np.where(m, G, 0)
    Q = (w * (g - (w * g).sum(0) / s) ** 2).sum(0)
    c = s - (w**2).sum(0) / s
    tau2 = np.clip((Q - (k - 1)) / np.where(c > 0, c, 1), 0, None)
    w = np.where(m, 1 / (np.where(m, V, 1) + tau2), 0)
    h = (w * (g - a) ** 2).sum(0) / np.maximum(k - 1, 1)
    h = np.sqrt(np.maximum(h, 1) if lower_limit else h)
    return a, se * h, k


R = []
for t, D in DATASETS.items():
    q = F[F.task == t]
    G = q[["g_" + d for d in D]].to_numpy(float).T
    n = np.array([[(L[(L.task == t) & (L.ds == d)].y == k).sum() for k in (1, 0)] for d in D], float)[:, :, None]
    V = (n[:, 0] + n[:, 1]) / (n[:, 0] * n[:, 1]) + G**2 / (2 * (n[:, 0] + n[:, 1]))
    tested = (np.isfinite(G).sum(0) > 1)
    c = lambda p: int((benjamini_hochberg(np.where(tested, p, np.nan)) < 0.05).sum())
    a, se, k = hartung_knapp(G, V)
    b, sb, _ = hartung_knapp(G, V, False)
    R.append(dict(task=t, tested=int(tested.sum()), random=int(q.sig.sum()), fixed=int(q.sig_fixed.sum()),
                  hartung_knapp=c(2 * student.sf(np.abs(a / se), np.maximum(k - 1, 1))),
                  hartung_knapp_no_limit=c(2 * student.sf(np.abs(b / sb), np.maximum(k - 1, 1)))))
    o = json.load(open("feature_summary.json"))[t]
    G, V = np.array(o["g"], float), np.array(o["se"], float) ** 2
    for limit in (True, False):
        a, se, k = hartung_knapp(G, V, limit)
        h = student.ppf(0.975, k - 1) * se
        print(t, "limit" if limit else "no limit", {x: (round(b, 2), round(b - e, 2), round(b + e, 2)) for x, b, e in zip(o["names"], a, h)})
R = pd.DataFrame(R)
R.to_csv("sensitivity_average.csv", index=False)
print(R.to_string(index=False))
