"""Step 5b. The classical models in the size-matched transfer test."""

import sys
from classical import *
from splits_matched import draw_persons


def select_parameters_matched(L, tr, build, G):
    y = L.y[tr].to_numpy()
    S = np.zeros((len(G), len(tr)))
    [
        S.__setitem__((slice(None), b), build(tr[a], tr[b], G))
        for a, b in StratifiedKFold(min(5, np.bincount(y).min()), shuffle=True, random_state=0).split(tr, y)
    ]
    return G[int(np.argmax([auc(y, s) for s in S]))]


def run_matched_job(nm, task, d, s, build, G, L, save=True):
    f = O / f"{nm}_{task}_matched_{d}_0_{s}.npz"
    if f.exists():
        return
    a, va, te = draw_persons(L, task, d, s)
    tr = np.r_[a, va]
    g = select_parameters_matched(L, tr, build, G)
    p = sg(build(tr, te, [g])[0])
    y = L.y[te].to_numpy()
    if save:
        np.savez(f, id=te, p=p, y=y, params_selected=str(g))
    return (nm, task, d, len(tr), ((p >= 0.5) == y).mean())


if __name__ == "__main__":
    J = []
    TRIAL = "trial" in sys.argv
    for task in ("pd", "dep", "sz", "ad"):
        L = load_persons()
        L = L[(L.task == task) & (L.condition == "main")]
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
        J += [(n, task, d, s, b, G, L) for n, (b, G) in M.items() for d in DATASETS[task] for s in range(3)]
    if TRIAL:
        J = [
            a
            for a in J
            if a[0] == "SVM"
            and a[2] in ("ds002778", "APAVA")
            and (a[3] == 0)
            or (a[0] == "TS" and a[2] == "APAVA" and (a[3] == 0))
        ]
    for r in Parallel(30)((delayed(run_matched_job)(*a, not TRIAL) for a in J)):
        if TRIAL:
            print("code check", r[:4], "(result not saved)")
    print("DONE CLASSICAL MATCHED", len(J), flush=True)
