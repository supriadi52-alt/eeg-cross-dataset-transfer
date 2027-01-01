"""Significant features when one dataset is left out -> leave_one_out.csv, and the effects of the significant features in the
two eye states of the same persons -> eye_state_same_persons.csv."""

import warnings, numpy as np, pandas as pd
from splits import *
from effects import *

warnings.filterwarnings("ignore")
L = load_persons()
F = pd.read_csv("feature_effects.csv", low_memory=False)
O, E_ = [], []


def count(G, V):
    *_, k, _, p = pool_effects(G, V)
    return int((benjamini_hochberg(np.where(k < 2, np.nan, p)) < 0.05).sum())


for task in DATASETS:
    z = np.load(f"features_{task}.npz")
    D = pd.DataFrame(z["D"].astype("f8"), index=z["id"])
    absolute = np.isin(z["names"][:, 0], ("abs", "activity", "offset"))
    T = L[L.task == task]
    f = F[F.task == task].reset_index(drop=True)

    def effect(q):
        x, y = D.loc[q.index].to_numpy(), q.y.to_numpy()
        return hedges_g(x[y == 1], x[y == 0])

    G, V = map(np.stack, zip(*[effect(T[(T.ds == d) & (T.condition == "main")]) for d in DATASETS[task]]))
    if "BrainLat" in DATASETS[task]:
        i = DATASETS[task].index("BrainLat")
        G[i, absolute] = V[i, absolute] = np.nan
    O.append((task, "none", count(G, V)))
    O += [(task, d, count(np.delete(G, i, 0), np.delete(V, i, 0))) for i, d in enumerate(DATASETS[task])]
    A = [d for d in DATASETS[task] if ((T.ds == d) & (T.condition == "other_eye")).any()]
    if not A or not f.sig.any():
        continue
    R = {c: [] for c in ("main", "other_eye")}
    for d in A:
        q = {c: T[(T.ds == d) & (T.condition == c)] for c in R}
        both = set(q["main"]["sub"]) & set(q["other_eye"]["sub"])
        for c in R:
            R[c].append(effect(q[c][q[c]["sub"].isin(both)]))
    (gm, sm), (go, so) = [pool_effects(*map(np.stack, zip(*R[c])))[:2] for c in R]
    s = f.sig.to_numpy() & np.isfinite(gm + go)
    sign = np.sign(f.g.to_numpy())
    E_.append((task, "+".join(A), int(f.sig.sum()), int((s & (np.sign(gm) == sign) & (np.abs(gm) > 1.96 * sm)).sum()),
               int((s & (np.sign(go) == np.sign(gm)) & (np.abs(go) > 1.96 * so)).sum()), np.median((gm * sign)[s]), np.median((go * sign)[s])))
pd.DataFrame(O, columns="task left_out significant".split()).to_csv("leave_one_out.csv", index=False)
E_ = pd.DataFrame(E_, columns="task datasets significant clear_main_eye_state clear_other_eye_state median_effect_main median_effect_other".split()).round(3)
E_.to_csv("eye_state_same_persons.csv", index=False)
print(pd.DataFrame(O).to_string(), "\n", E_.to_string())
