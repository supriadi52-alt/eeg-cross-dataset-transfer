"""Splits shared by all models.

transfer: one dataset left out. within: five-fold cross-validation over the persons of one dataset.
Validation: 10% of the training persons per dataset and class (at least one)."""

import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold

DATASETS = dict(
    pd=["ds002778", "ds003490", "ds004584", "ds007526", "TURKU", "TDBRAIN_PD"],
    dep=["TDBRAIN", "ds003478", "HUSM", "MODMA", "EDRA"],
    sz=["ASEEG", "Racz", "MSU"],
    ad=["ds004504", "BrainLat", "ADFSU", "APAVA"],
)


def load_persons():
    L = pd.read_csv("persons.csv", dtype={"sub": str}).set_index("id")
    L["sex"] = L.sex.fillna("")
    return L[L.nw > 0]


def splits(task, L=None):
    L = load_persons() if L is None else L
    U = L[(L.task == task) & (L.condition == "main")]
    for d in DATASETS[task]:
        I = U.index[U.ds == d].to_numpy()
        y = U.y[I].to_numpy()
        off = L.index[(L.task == task) & (L.ds == d) & (L.condition == "OFF")].to_numpy()
        yield ("transfer", d, 0, U.index[U.ds != d].to_numpy(), I, off)
        for k, (a, b) in enumerate(StratifiedKFold(5, shuffle=True, random_state=2026).split(I, y)):
            yield ("within", d, k, I[a], I[b], np.array([], int))


def hold_out_validation(L, tr, seed):
    r = np.random.default_rng(1000 + seed)
    va = []
    for (d, y), q in L.loc[tr].groupby(["ds", "y"]):
        va += list(r.choice(q.index.to_numpy(), max(1, round(0.1 * len(q))), replace=False))
    va = np.array(sorted(va))
    return (np.setdiff1d(tr, va), va)
