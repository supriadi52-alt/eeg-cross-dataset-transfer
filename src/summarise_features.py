"""Step 8. Summary features averaged over channels and the counts of the feature table -> feature_summary.json."""

import re, json, os, warnings, numpy as np, pandas as pd

warnings.filterwarnings("ignore")
from splits import *
from scipy.stats import norm, spearmanr
from sklearn.metrics import roc_auc_score as auc
from effects import *

L = load_persons()
rng = np.random.default_rng(0)
O = {}


def summary_features(t):
    z = np.load(f"features_{t}.npz")
    nm = z["names"]
    D = z["D"].astype(float)
    X = {}
    f = np.where(nm[:, 0] == "rel", pd.to_numeric(pd.Series(nm[:, 2]), errors="coerce"), -1)
    for n, a, b in (("Delta", 1, 4), ("Theta", 4, 8), ("Alpha", 8, 13), ("Beta", 13, 30), ("Gamma", 30, 45)):
        P = 10 ** D[:, nm[:, 0] == "rel"]
        P = P.reshape(len(D), -1, 44)
        X[n] = np.log10(P[:, :, a - 1 : b - 1].sum(2)).mean(1)
    for n, k in (
        ("Alpha peak frequency", "apf"),
        ("Aperiodic exponent", "exponent"),
        ("Sample entropy", "sampen"),
        ("Hjorth complexity", "complexity"),
    ):
        X[n] = np.nanmean(D[:, nm[:, 0] == k], 1)
    C = np.stack([D[:, (nm[:, 0] == "rel") & (f == k)].mean(1) for k in range(1, 45)], 1)
    return (pd.DataFrame(np.column_stack([*X.values(), C]), index=z["id"]), list(X))


r3 = lambda a: [None if not np.isfinite(v) else round(float(v), 3) for v in np.ravel(a)]
for t in DATASETS:
    X, N = summary_features(t)
    T = L[L.task == t]
    n = len(N)
    G, V = ([], [])
    for d in DATASETS[t]:
        q = T[(T.ds == d) & (T.condition == "main")]
        x = X.loc[q.index].to_numpy()
        y = q.y.to_numpy()
        g, v = hedges_g(x[y == 1], x[y == 0])
        G.append(g)
        V.append(v)
    G, V = (np.stack(G), np.stack(V))
    g, se, k, I2, p = pool_effects(G, V)
    o = O[t] = dict(
        names=N,
        ds=DATASETS[t],
        g=[r3(a[:n]) for a in G],
        se=[r3(np.sqrt(a[:n])) for a in V],
        gp=r3(g[:n]),
        sep=r3(se[:n]),
        I2=r3(I2[:n]),
        curve=[[round(float(b), 2) for b in a[n:]] for a in G],
        curve_pooled=[round(float(b), 2) for b in g[n:]],
        curve_se=[round(float(b), 3) for b in se[n:]],
    )
    A = []
    for d in DATASETS[t]:
        q = T[(T.ds == d) & (T.condition == "main") & T.age.notna() & (T.sex != "")]
        if len(q) < 10:
            continue
        x = X.loc[q.index].to_numpy()[:, :n]
        ok = np.isfinite(x).all(1)
        q = q[ok]
        x = x[ok]
        y = q.y.to_numpy()
        a, v = adjusted_effect(x, y, q.age.to_numpy(float), q.sex.isin(["F", "a"]).to_numpy(float))
        u, w = hedges_g(x[y == 1], x[y == 0])
        A.append((a, v, u, w))
    a = [np.stack(b) for b in zip(*A)]
    ga, sa, *_ = pool_effects(a[0], a[1])
    gu, su, *_ = pool_effects(a[2], a[3])
    o["age"] = [r3(gu), r3(su), r3(ga), r3(sa)]
    o["k_age"] = len(A)
    M = [d for d in DATASETS[t] if ((T.ds == d) & (T.condition == "other_eye")).any()]
    R = []
    for k_ in ("main", "other_eye"):
        S = []
        for d in M:
            m = T[(T.ds == d) & (T.condition == "other_eye")]
            q = T[(T.ds == d) & (T.condition == k_)]
            q = q[q["sub"].isin(m["sub"])]
            x = X.loc[q.index].to_numpy()[:, :n]
            S.append(hedges_g(x[q.y.to_numpy() == 1], x[q.y.to_numpy() == 0]))
        a, b, *_ = pool_effects(np.stack([s[0] for s in S]), np.stack([s[1] for s in S]))
        R += [r3(a), r3(b)]
    o["other_eye"] = R
    o["ds_eye"] = M
    if t == "pd":
        R = []
        for k_ in ("main", "OFF"):
            S = []
            for d in ("ds002778", "ds003490"):
                q = T[(T.ds == d) & (T.condition == k_) & (T.y == 1)]
                c = T[(T.ds == d) & (T.condition == "main") & (T.y == 0)]
                S.append(hedges_g(X.loc[q.index].to_numpy()[:, :n], X.loc[c.index].to_numpy()[:, :n]))
            a, b, *_ = pool_effects(np.stack([s[0] for s in S]), np.stack([s[1] for s in S]))
            R += [r3(a), r3(b)]
        o["medication"] = R
F = pd.read_csv("feature_effects.csv", low_memory=False)
GROUPS = {
    "spectral": ("abs", "rel", "offset", "exponent", "apf"),
    "transfer": ("corr", "wpli"),
    "time": ("var", "sampen", "activity", "mobility", "complexity"),
    "asymmetry": ("asym",),
}
H = {}
for t, q in F.groupby("task"):
    for k, v in {**GROUPS, "all_features": sum(GROUPS.values(), ())}.items():
        s = q[q.feature.isin(v)]
        g = s[s.sig]
        H[f"{t}_{k}"] = [
            int(s.p.notna().sum()),
            len(g),
            int((g.n_same_direction == g.k).sum()),
            int((g.persists_age_sex == True).sum()),
            int((g.persists_eye == True).sum()),
            int((g.persists_OFF == True).sum()) if t == "pd" else None,
        ]
O["counts"] = H
json.dump(O, open("feature_summary.json", "w"))
print(len(json.dumps(O)))
print(json.dumps(H))
for t in DATASETS:
    o = O[t]
    print(t)
    [
        print(
            "  %-22s" % n,
            "g %s I2 %s | per dataset %s | age and sex %s->%s | eye state %s->%s"
            % (
                a,
                b,
                [c[i] for c in o["g"]],
                o["age"][0][i],
                o["age"][2][i],
                o["other_eye"][0][i],
                o["other_eye"][2][i],
            ),
            (
                "| ON %s OFF %s+-%s" % (o["medication"][0][i], o["medication"][2][i], o["medication"][3][i])
                if t == "pd"
                else ""
            ),
        )
        for i, (n, a, b) in enumerate(zip(o["names"], o["gp"], o["I2"]))
    ]
