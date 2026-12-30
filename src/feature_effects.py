"""Step 4. Effect of every feature in every dataset, average effect, and the tests of non-disease factors -> feature_effects.csv."""

import numpy as np, pandas as pd, warnings
from splits import *
from effects import *

warnings.filterwarnings("ignore")
L = load_persons()
R = []
for task in ("pd", "dep", "sz", "ad"):
    z = np.load(f"features_{task}.npz")
    D = pd.DataFrame(z["D"].astype("f8"), index=z["id"])
    nm = z["names"]
    T = L[L.task == task]
    absolute = np.isin(nm[:, 0], ("abs", "activity", "offset"))
    X = lambda q: D.loc[q.index].to_numpy()
    G, V = ({}, {})
    for d in DATASETS[task]:
        q = T[(T.ds == d) & (T.condition == "main")]
        x = X(q)
        y = q.y.to_numpy()
        g, v = hedges_g(x[y == 1], x[y == 0])
        if d == "BrainLat":
            g[absolute] = np.nan
            v[absolute] = np.nan
        G[d], V[d] = (g, v)
    A, B = (np.stack([*G.values()]), np.stack([*V.values()]))
    g, se, k, I2, p = pool_effects(A, B)
    g[k < 2] = np.nan
    p[k < 2] = np.nan
    q_ = benjamini_hochberg(p)
    t = pd.DataFrame(
        dict(
            task=task,
            feature=nm[:, 0],
            location=nm[:, 1],
            band=nm[:, 2],
            **{"g_" + d: G[d] for d in G},
            k=k,
            n_same_direction=np.where(g > 0, (A > 0).sum(0), (A < 0).sum(0)),
            g=g,
            lo=g - 1.96 * se,
            hi=g + 1.96 * se,
            I2=I2,
            p=p,
            q=q_,
        )
    )
    t["sig"] = q_ < 0.05
    fixed = pool_effects(A, B, "fixed")[4]
    fixed[k < 2] = np.nan
    t["sig_fixed"] = benjamini_hochberg(fixed) < 0.05
    Ga, Va, Gu, Vu = ([], [], [], [])
    used = []
    for d in DATASETS[task]:
        q = T[(T.ds == d) & (T.condition == "main") & T.age.notna() & (T.sex != "")]
        if len(q) < 10 or q.y.nunique() < 2:
            continue
        x = X(q)
        y = q.y.to_numpy()
        a, v = adjusted_effect(x, y, q.age.to_numpy(float), q.sex.isin(["F", "a"]).to_numpy(float))
        u, w = hedges_g(x[y == 1], x[y == 0])
        if d == "BrainLat":
            for c in (a, v, u, w):
                c[absolute] = np.nan
        u[np.isnan(a)] = np.nan
        a[np.isnan(u)] = np.nan
        Ga.append(a)
        Va.append(v)
        Gu.append(u)
        Vu.append(w)
        used.append(f"{d}({len(q)})")
    ga, sa, ka, _, _ = pool_effects(np.stack(Ga), np.stack(Va))
    gu, su, *_ = pool_effects(np.stack(Gu), np.stack(Vu))
    t["g_unadjusted_same_persons"] = gu
    t["g_age_sex"] = ga
    t["lo_age_sex"] = ga - 1.96 * sa
    t["hi_age_sex"] = ga + 1.96 * sa
    t["persists_age_sex"] = (ka > 0) & (np.sign(ga) == np.sign(gu)) & (np.abs(ga) > 1.96 * sa)
    print("\n#####", task, "age and sex in", used)
    E = [(d, k_) for d in DATASETS[task] for k_ in ("other_eye",) if ((T.ds == d) & (T.condition == k_)).any()]
    Ge, Ve, Gm, Vm = ([], [], [], [])
    for d, _ in E:
        e = T[(T.ds == d) & (T.condition == "other_eye")]
        m = T[(T.ds == d) & (T.condition == "main") & T["sub"].isin(e["sub"])]
        e = e[e["sub"].isin(m["sub"])]
        for q, g1, v1 in ((e, Ge, Ve), (m, Gm, Vm)):
            x = X(q)
            y = q.y.to_numpy()
            a, b = hedges_g(x[y == 1], x[y == 0])
            g1.append(a)
            v1.append(b)
    if E:
        ge, see, *_ = pool_effects(np.stack(Ge), np.stack(Ve))
        gm, *_ = pool_effects(np.stack(Gm), np.stack(Vm))
        t["g_other_eye"] = ge
        t["g_main_eye"] = gm
        t["persists_eye"] = (np.sign(ge) == np.sign(gm)) & (np.abs(ge) > 1.96 * see)
        print(
            "other eye state:",
            [d for d, _ in E],
            "correlation of effects over features %.2f"
            % np.corrcoef(ge[np.isfinite(ge + gm)], gm[np.isfinite(ge + gm)])[0, 1],
        )
    if task == "pd":
        Go, Vo, Gp, Vp, Gn, Vn = ([], [], [], [], [], [])
        for d in ("ds002778", "ds003490"):
            o = T[(T.ds == d) & (T.condition == "OFF")].set_index("sub")
            n = T[(T.ds == d) & (T.condition == "main") & (T.y == 1)].set_index("sub")
            c = T[(T.ds == d) & (T.condition == "main") & (T.y == 0)]
            xo, xn, xc = [
                D.loc[L.index[(L.ds == d) & (L.condition == k_) & (L.y == y_)].to_numpy()].to_numpy()
                for k_, y_ in (("OFF", 1), ("main", 1), ("main", 0))
            ]
            assert list(o.index) == list(n.index)
            a, b = hedges_g(xo, xc)
            Go.append(a)
            Vo.append(b)
            a, b = hedges_g(xn, xc)
            Gn.append(a)
            Vn.append(b)
            s = xn - xo
            m = len(s)
            dz = s.mean(0) / s.std(0, ddof=1) * (1 - 3 / (4 * m - 5))
            Gp.append(dz)
            Vp.append(1 / m + dz**2 / (2 * m))
        go, so, *_ = pool_effects(np.stack(Go), np.stack(Vo))
        gn, *_ = pool_effects(np.stack(Gn), np.stack(Vn))
        gp, sp_, *_, pp = pool_effects(np.stack(Gp), np.stack(Vp))
        t["g_OFF"] = go
        t["g_ON"] = gn
        t["persists_OFF"] = (np.sign(go) == np.sign(t.g)) & (np.abs(go) > 1.96 * so)
        t["dz_ON_OFF"] = gp
        t["q_ON_OFF"] = benjamini_hochberg(pp)
    R.append(t)
    s = t[t.sig]
    print(
        "features",
        len(t),
        "tested",
        int(t.p.notna().sum()),
        "significant",
        len(s),
        "| significant with the same direction in all datasets",
        int((s.n_same_direction == s.k).sum()),
        "| median I2 of the significant features %.2f" % s.I2.median(),
    )
    c = [a for a in ("persists_age_sex", "persists_eye", "persists_OFF") if a in t]
    print(
        t.assign(all_features=t.sig & (t.n_same_direction == t.k))
        .groupby("feature", sort=False)
        .agg(n=("p", "count"), significant=("sig", "sum"), same_direction_all=("all_features", "sum"))
        .join(s.groupby("feature")[c].sum())
        .fillna(0)
        .astype(int)
        .to_string()
    )
    g2 = [a for a in t if a.startswith("g_") and a[2:] in DATASETS[task]]
    W = t[g2].dropna()
    print("correlation of effects between datasets (relative features)")
    print(t[~np.isin(t.feature, ("abs", "activity", "offset"))][g2].corr().round(2).to_string())
    top = s[s.n_same_direction == s.k].copy()
    top["a"] = top.g.abs()
    print(
        top.sort_values("a", ascending=False)
        .head(12)[["feature", "location", "band", "k", "g", "lo", "hi", "I2"] + c]
        .round(2)
        .to_string()
    )
R = pd.concat(R)
R.to_csv("feature_effects.csv", index=False)
W = R.assign(s=np.sign(R.g) * R.sig).pivot_table(
    index=["feature", "location", "band"], columns="task", values="s", aggfunc="first"
)
print(
    "\n##### SPECIFICITY: significant features also significant with the same / opposite direction in another disorder"
)
for a in W:
    q = W[W[a].fillna(0) != 0]
    print(a, len(q), {b: (int((q[b] == q[a]).sum()), int((q[b] == -q[a]).sum())) for b in W if b != a})
