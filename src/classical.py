"""Step 5a. Support vector machine, tangent-space logistic regression, the age and sex baseline and one model per feature group.

Hyperparameters are selected by five-fold cross-validation in the training persons. Results: runs/<model>_<task>_<setting>_<dataset>_<fold>_<seed>.npz
"""

import os, sys, warnings

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from pathlib import Path
from splits import *
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score as auc
from sklearn.model_selection import StratifiedKFold
from pyriemann.tangentspace import TangentSpace
from pyriemann.utils.mean import mean_riemann

BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
O = Path("runs")
O.mkdir(exist_ok=True)
GROUPS = dict(
    spectral=("rel", "exponent", "apf"),
    interchannel=("corr", "wpli"),
    time=("var", "sampen", "mobility", "complexity"),
    asymmetry=("asym",),
)


def covariances(task):
    f = f"cov_{task}.npz"
    if os.path.exists(f):
        z = np.load(f)
        return (z["S"], z["id"])
    z = np.load(f"data_{task}.npz")
    X, g = (z["X"], z["g"])
    ids = np.unique(g)
    fr = np.arange(501) * 0.25

    def process_one(i):
        a, b = (np.searchsorted(g, i), np.searchsorted(g, i, side="right"))
        F = np.fft.rfft(X[a:b].astype("f8") * np.hanning(1000))
        n = 0
        o = []
        for u, v in BANDS:
            A = F[..., (fr >= u) & (fr < v)]
            A = np.moveaxis(A, 1, 0).reshape(A.shape[1], -1)
            A = np.concatenate([A.real, A.imag], 1)
            p, m = A.shape
            S = A @ A.T / m
            mu = np.trace(S) / p
            al = (S**2).mean()
            num = al + mu**2
            den = (m + 1) * (al - mu**2 / p)
            r = min(num / den, 1.0) if den > 0 else 1.0
            S = (1 - r) * S + r * mu * np.eye(p)
            o.append(S / mu)
        return np.stack(o)

    S = np.stack(Parallel(32)((delayed(process_one)(i) for i in ids)))
    np.savez(f, S=S, id=ids)
    return (S, ids)


sg = lambda s: 1 / (1 + np.exp(-np.clip(s, -30, 30)))


def sample_weights(L, i):
    c = L.loc[i].groupby(["ds", "y"]).ds.transform("size").to_numpy()
    w = 1 / c
    return w / w.mean()


def select_parameters(L, tr, build, G, seed=0):
    q = (L.ds[tr] + L.y[tr].astype(str)).to_numpy()
    y = L.y[tr].to_numpy()
    d = L.ds[tr].to_numpy()
    m = min(5, pd.Series(q).value_counts().min())
    S = np.zeros((len(G), len(tr)))
    for a, b in StratifiedKFold(max(2, m), shuffle=True, random_state=seed).split(tr, q):
        S[:, b] = build(tr[a], tr[b], G)
    v = [np.mean([auc(y[d == e], s[d == e]) for e in np.unique(d)]) for s in S]
    return G[int(np.argmax(v))]


def norm(A, a, B):
    m = np.nanmedian(A[a], 0)
    m = np.where(np.isfinite(m), m, 0)
    f = lambda i: np.where(np.isfinite(A[i]), A[i], m)
    T = f(a)
    mu, sd = (T.mean(0), T.std(0) + 1e-08)
    return ((T - mu) / sd, [(f(b) - mu) / sd for b in B])


def model_svm(D, L):

    def build(a, b, G):
        T, (U,) = norm(D, a, [b])
        y = L.y[a].to_numpy()
        w = sample_weights(L, a)
        n = T.shape[1]
        return np.stack([SVC(C=c, gamma=g / n).fit(T, y, sample_weight=w).decision_function(U) for c, g in G])

    return (build, [(c, g) for c in (0.1, 1, 10, 100) for g in (0.1, 1, 10)])


def model_ts(S, L):

    def build(a, b, G):
        T, U = ([], [])
        for k in range(S.shape[1]):
            t = TangentSpace(metric="riemann").fit(S[a, k])
            T.append(t.transform(S[a, k]))
            U.append(t.transform(S[b, k]))
        T, U = (np.concatenate(T, 1), np.concatenate(U, 1))
        mu, sd = (T.mean(0), T.std(0) + 1e-08)
        T, U = ((T - mu) / sd, (U - mu) / sd)
        V = np.linalg.svd(T, full_matrices=False)[2].T
        y = L.y[a].to_numpy()
        w = sample_weights(L, a)
        return np.stack(
            [LogisticRegression(C=c, max_iter=2000).fit(T @ V, y, sample_weight=w).decision_function(U @ V) for c in G]
        )

    return (build, list(10.0 ** np.arange(-6, 2)))


def model_age_sex(D, L):

    def build(a, b, G):
        T, (U,) = norm(D, a, [b])
        return np.stack(
            [
                LogisticRegression(C=1.0)
                .fit(T, L.y[a].to_numpy(), sample_weight=sample_weights(L, a))
                .decision_function(U)
                for _ in G
            ]
        )

    return (build, [0])


def run_job(nm, task, setting, d, k, tr, te, off, build, G, L):
    f = O / f"{nm}_{task}_{setting}_{d}_{k}_0.npz"
    if f.exists():
        return
    g = G[0] if len(G) == 1 else select_parameters(L, tr, build, G)
    np.savez(
        f,
        id=te,
        p=sg(build(tr, te, [g])[0]),
        y=L.y[te].to_numpy(),
        id_off=off,
        p_off=sg(build(tr, off, [g])[0]) if len(off) else [],
        params_selected=str(g),
    )


if __name__ == "__main__":
    J = []
    for task in ("pd", "dep", "sz", "ad"):
        L = load_persons()
        L = L[(L.task == task) & L.condition.isin(["main", "OFF"])]
        N = int(L.index.max()) + 1
        z = np.load(f"features_{task}.npz")
        nm = [a[0] for a in z["names"]]
        D = np.full((N, z["D"].shape[1]), np.nan, "f4")
        j = z["id"] < N
        D[z["id"][j]] = z["D"][j]
        S0, ids = covariances(task)
        j = ids < N
        S = np.zeros((N,) + S0.shape[1:])
        S[ids[j]] = S0[j]

        def select_features(ks):
            m = np.isin(nm, ks)
            m &= ~np.isin(nm, ("wpli", "var")) if task == "ad" else True
            return D[:, m]

        M = {
            "SVM": model_svm(select_features(sum(GROUPS.values(), ())), L),
            "TS": model_ts(S, L),
            **{"SVM-" + k: model_svm(select_features(v), L) for k, v in GROUPS.items()},
        }
        for n_, (b, G) in M.items():
            J += [(n_, task, *t, b, G, L) for t in splits(task, L)]
        E = L[L.age.notna() & (L.sex != "")]
        ok = [d for d in DATASETS[task] if (E.ds == d).any()]
        W = E[E.condition == "main"]
        for d in ok:
            A = np.full((N, 2), np.nan)
            A[E.index, 0] = E.age
            A[E.index, 1] = E.sex.isin(["F", "a"])
            b, G = model_age_sex(A, E)
            I = W.index[W.ds == d].to_numpy()
            if len(ok) > 1:
                J.append(
                    ("AgeSex", task, "transfer", d, 0, W.index[W.ds != d].to_numpy(), I, np.array([], int), b, G, E)
                )
            for k, (p, q) in enumerate(StratifiedKFold(5, shuffle=True, random_state=2026).split(I, W.y[I])):
                J.append(("AgeSex", task, "within", d, k, I[p], I[q], np.array([], int), b, G, E))
    print(len(J), "jobs", flush=True)
    J.sort(key=lambda a: a[0] != "TS")
    Parallel(int(os.environ.get("NJ", 30)))((delayed(run_job)(*a) for a in J))
    print("DONE", flush=True)
