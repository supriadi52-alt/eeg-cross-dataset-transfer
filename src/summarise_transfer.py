"""Step 7. Balanced accuracy and AUROC per dataset, disorder means with bootstrap intervals, OFF recordings and the factors related to transfer
-> transfer_summary.json and transfer_factors.csv."""

import json, numpy as np, os, warnings, pandas as pd

warnings.filterwarnings("ignore")
from splits import *
from sklearn.metrics import roc_auc_score as auc
from scipy.stats import spearmanr

M = ["SVM", "TS", "EEGNet", "Conformer", "Medformer", "LaBraM"]
rng = np.random.default_rng(0)
O = {}
P = {}


def load_runs(m, t, c, d):
    S = []
    for s in range(3):
        I, p, y = ([], [], [])
        for k in range(5 if c == "within" else 1):
            f = f"runs/{m}_{t}_{c}_{d}_{k}_{s}.npz"
            if not os.path.exists(f):
                break
            z = np.load(f, allow_pickle=True)
            I.append(z["id"])
            p.append(z["p"])
            y.append(z["y"])
        if I:
            I, p, y = map(np.concatenate, (I, p, y))
            o = np.argsort(I)
            S.append((p[o], y[o]))
    return S


bal = lambda ok, y: 50 * (ok[y == 1].mean() + ok[y == 0].mean())  # balanced accuracy
a_ = lambda p, y: bal((p >= 0.5) == y, y)
for m in M + ["AgeSex", "SVM-spectral", "SVM-interchannel", "SVM-time", "SVM-asymmetry"]:
    for t in DATASETS:
        for d in DATASETS[t]:
            for c in ("within", "matched", "transfer"):
                S = load_runs(m, t, c, d)
                if S:
                    assert len(S) == (1 if (m in ("SVM", "TS", "AgeSex") or "-" in m) and c != "matched" else 3), (
                        m,
                        t,
                        d,
                        c,
                        len(S),
                    )
                    A = [a_(*s) for s in S]
                    U = [100 * auc(y, p) for p, y in S]
                    sd = lambda v: round(float(np.std(v, ddof=1)), 1) if len(v) > 1 else None
                    O[f"{m}|{t}|{d}|{c}"] = [round(float(np.mean(A)), 1), sd(A), round(float(np.mean(U)), 1), sd(U)]
                    P[m, t, d, c] = S
CI = {}
from joblib import Parallel, delayed
from scipy.stats import rankdata


def fast_auc(p, y):
    r = rankdata(p)
    n = int(y.sum())
    return 100 * (r[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n))


def bootstrap(m, t, PT):
    r = np.random.default_rng(0)
    D = DATASETS[t]
    o = {}
    B = {c: [] for c in ("within", "matched", "transfer")}
    U = {c: [] for c in B}
    Q = {
        (d, c): (
            np.mean([s[0] for s in PT[d, c]], 0),
            PT[d, c][0][1],
            np.mean([(s[0] >= 0.5) == s[1] for s in PT[d, c]], 0),
        )
        for d in D
        for c in B
    }
    for _ in range(2000):
        ix = {}
        for d in D:
            y = Q[d, "transfer"][1]
            ix[d] = np.concatenate([r.choice(np.where(y == k)[0], (y == k).sum()) for k in (0, 1)])
        for c in B:
            B[c].append(np.mean([bal(Q[d, c][2][ix[d]], Q[d, c][1][ix[d]]) for d in D]))
            U[c].append(np.mean([fast_auc(Q[d, c][0][ix[d]], Q[d, c][1][ix[d]]) for d in D]))
    B = {c: np.array(v) for c, v in B.items()}
    q = lambda v: np.percentile(v, [2.5, 97.5]).round(1).tolist()
    for c in B:
        o[f"{m}|{t}|{c}"] = (
            [round(float(np.mean([O[f"{m}|{t}|{d}|{c}"][k] for d in D])), 1) for k in (0, 2)] + q(B[c]) + q(U[c])
        )
    e = lambda c: np.mean([O[f"{m}|{t}|{d}|{c}"][0] for d in D])
    o[f"{m}|{t}|difference"] = [
        round(e("matched") - e("within"), 1),
        *q(B["matched"] - B["within"]),
        round(e("transfer") - e("matched"), 1),
        *q(B["transfer"] - B["matched"]),
    ]
    return o


for d in DATASETS:
    for e in DATASETS[d]:
        assert all(((P["SVM", d, e, c][0][1] == P["SVM", d, e, "transfer"][0][1]).all() for c in ("within", "matched")))
for o in Parallel(24)(
    (
        delayed(bootstrap)(
            m, t, {(d, c): P[m, t, d, c] for d in DATASETS[t] for c in ("within", "matched", "transfer")}
        )
        for m in M
        for t in DATASETS
    )
):
    CI.update(o)
json.dump(dict(O=O, CI=CI), open("transfer_summary.json", "w"))
for t in DATASETS:
    print("##", t)
    [
        print(
            f"{m:10s}",
            {c: CI[f"{m}|{t}|{c}"] for c in ("within", "matched", "transfer")},
            "difference",
            CI[f"{m}|{t}|difference"],
        )
        for m in M
    ]
print("## OFF")
for m in M:
    r = []
    for d in ("ds002778", "ds003490"):
        for s in range(3):
            f = f"runs/{m}_pd_transfer_{d}_0_{s}.npz"
            if os.path.exists(f):
                z = np.load(f, allow_pickle=True)
                p, y, o = (z["p"], z["y"], z["p_off"])
                c = p[y == 0]
                r.append(
                    (
                        d,
                        100 * auc(y, p),
                        100 * auc(np.r_[c * 0, o * 0 + 1], np.r_[c, o]),
                        100 * (p[y == 1] >= 0.5).mean(),
                        100 * (o >= 0.5).mean(),
                    )
                )
    r = pd.DataFrame(r).groupby(0).mean()
    print(m, r.round(1).to_dict("index"), "mean", r.mean().round(1).tolist())
print("## factors related to transfer")
F = pd.read_csv("feature_effects.csv", low_memory=False)
F = F[~F.feature.isin(["abs", "activity", "offset"])]
B = []
Lx = load_persons()
for t in DATASETS:
    q = F[F.task == t]
    if t == "ad":
        q = q[~q.feature.isin(["wpli", "var"])]
    for d in DATASETS[t]:
        n = {e: Lx[(Lx.task == t) & (Lx.ds == e) & (Lx.condition == "main")].y.value_counts() for e in DATASETS[t]}
        w = {e: 1 / (1 / n[e][1] + 1 / n[e][0]) for e in DATASETS[t] if e != d}
        g = sum((q["g_" + e] * w[e] for e in w)) / sum(w.values())
        r = np.corrcoef(g.fillna(0), q["g_" + d].fillna(0))[0, 1]
        k = lambda c, i: np.mean([O[f"{m}|{t}|{d}|{c}"][i] for m in M])
        pt = 100 * np.mean([np.mean([(s[0] >= 0.5).mean() for s in P[m, t, d, "transfer"]]) for m in M])
        y = P["SVM", t, d, "transfer"][0][1]
        B.append((t, d, k("within", 2), r, k("transfer", 2), k("transfer", 0), pt, 100 * y.mean()))
B = pd.DataFrame(
    B, columns="t d within_auc agreement transfer_auc transfer_acc predicted_patients actual_patients".split()
)
B.to_csv("transfer_factors.csv", index=False)
print(B.round(2).to_string())
[print(a, "vs transfer_auc rho %.2f p %.3f" % spearmanr(B[a], B.transfer_auc)) for a in ("within_auc", "agreement")]
for t in DATASETS:
    print(
        t,
        [
            (
                m,
                round(np.mean([O[f"{m}|{t}|{d}|transfer"][0] for d in DATASETS[t]]), 1),
                round(np.mean([O[f"{m}|{t}|{d}|transfer"][2] for d in DATASETS[t]]), 1),
            )
            for m in ("SVM-spectral", "SVM-interchannel", "SVM-time", "SVM-asymmetry")
        ],
    )
