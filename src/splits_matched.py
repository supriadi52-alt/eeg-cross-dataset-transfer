"""Size-matched transfer: training persons come from the other datasets, but their number equals 80% of the test dataset, as within it.

The proportion of patients is kept, persons are redrawn for every seed and spread as evenly as possible over the other datasets.
If the other datasets hold too few persons of a class, both classes are reduced by the same factor."""

import numpy as np
from splits import *


def draw_persons(L, task, d, seed):
    U = L[(L.task == task) & (L.condition == "main")]
    te = U.index[U.ds == d].to_numpy()
    O = U[U.ds != d]
    r = np.random.default_rng([2026, seed, DATASETS[task].index(d)])
    n = {y: round(0.8 * int((U.y[te] == y).sum())) for y in (1, 0)}
    f = min(1.0, *[int((O.y == y).sum()) / n[y] for y in n])
    a, va = ([], [])
    for y in (1, 0):
        P = {e: list(r.permutation(q.index.to_numpy())) for e, q in O[O.y == y].groupby("ds")}
        m = int(n[y] * f + 1e-09)
        s = []
        while len(s) < m:
            for e in r.permutation(sorted((e for e in P if P[e]))):
                if len(s) < m:
                    s.append(P[e].pop())
        s = np.array(s)
        s = s[r.permutation(len(s))]
        k = max(1, round(0.1 * m))
        va += list(s[:k])
        a += list(s[k:])
    return (np.array(sorted(a)), np.array(sorted(va)), te)


def matched_splits(task, L, seed):
    for d in DATASETS[task]:
        a, va, te = draw_persons(L, task, d, seed)
        assert not (set(a) | set(va)) & set(te) and (not set(a) & set(va))
        yield ("matched", d, 0, (a, va), te, np.array([], int))
