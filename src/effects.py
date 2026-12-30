"""Effect sizes, random-effects average, false discovery rate and adjustment for age and sex."""

import numpy as np
from scipy.stats import norm


def hedges_g(a, b):
    """Hedges g (patients minus controls) and its variance."""
    n1, n0 = ((~np.isnan(a)).sum(0), (~np.isnan(b)).sum(0))
    sp = np.sqrt(((n1 - 1) * np.nanvar(a, 0, ddof=1) + (n0 - 1) * np.nanvar(b, 0, ddof=1)) / (n1 + n0 - 2))
    g = (np.nanmean(a, 0) - np.nanmean(b, 0)) / sp * (1 - 3 / (4 * (n1 + n0) - 9))
    v = (n1 + n0) / (n1 * n0) + g**2 / (2 * (n1 + n0))
    m = (n1 < 5) | (n0 < 5) | ~np.isfinite(g)
    g[m] = np.nan
    v[m] = np.nan
    return (g, v)


def pool_effects(G, V, method="random"):
    """Average effect over datasets -> g, SE, number of datasets, I2, p.

    random: DerSimonian and Laird (article). fixed: weights 1/v (sensitivity analysis)."""
    m = np.isfinite(G)
    g = np.where(m, G, 0)
    w = np.where(m, 1 / np.where(m, V, 1), 0)
    k = m.sum(0)
    s = np.where(k > 0, w.sum(0), np.nan)
    Q = (w * (g - (w * g).sum(0) / s) ** 2).sum(0)
    I2 = np.where(k > 1, np.clip((Q - (k - 1)) / np.where(Q > 0, Q, 1), 0, 1), np.nan)
    if method == "random":
        c = s - (w**2).sum(0) / s
        tau2 = np.where(k > 1, np.clip((Q - (k - 1)) / np.where(c > 0, c, 1), 0, None), 0)
        w = np.where(m, 1 / (np.where(m, V, 1) + tau2), 0)
        s = np.where(k > 0, w.sum(0), np.nan)
    a = (w * g).sum(0) / s
    se = np.sqrt(1 / s)
    return a, se, k, I2, 2 * norm.sf(np.abs(a / se))


def benjamini_hochberg(p):
    m = np.isfinite(p)
    q = np.full(len(p), np.nan)
    a = p[m]
    o = np.argsort(a)
    r = a[o] * len(a) / np.arange(1, len(a) + 1)
    r = np.minimum.accumulate(r[::-1])[::-1]
    t = np.empty(len(a))
    t[o] = np.minimum(r, 1)
    q[m] = t
    return q


def adjusted_effect(x, y, age, sex):
    """Standardised effect of the diagnosis in a linear model with age and sex."""
    n = len(y)
    P = (np.full(x.shape[1], np.nan), np.full(x.shape[1], np.nan), np.full(x.shape[1], np.nan))
    ok = np.isfinite(x).all(0)
    Z = np.column_stack([np.ones(n), y, (age - age.mean()) / age.std()] + ([sex] if 0 < sex.mean() < 1 else []))
    I = np.linalg.inv(Z.T @ Z)
    B = I @ Z.T @ x[:, ok]
    r = x[:, ok] - Z @ B
    s2 = (r**2).sum(0) / (n - Z.shape[1])
    r0 = x[:, ok] - np.where(y[:, None] == 1, x[y == 1][:, ok].mean(0), x[y == 0][:, ok].mean(0))
    sd = np.sqrt((r0**2).sum(0) / (n - 2))
    J = 1 - 3 / (4 * n - 9)
    P[0][ok] = B[1] / sd * J
    P[1][ok] = s2 * I[1, 1] / sd**2
    return (P[0], P[1])
