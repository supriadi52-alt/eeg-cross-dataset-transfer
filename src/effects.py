"""Effect sizes, fixed-effects average, false discovery rate and adjustment for age and sex."""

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


def pool_effects(G, V):
    """Precision-weighted average -> g, SE, number of datasets, I2, p."""
    w = 1 / V
    m = np.isfinite(G)
    w = np.where(m, w, 0)
    s = w.sum(0)
    s = np.where(s > 0, s, np.nan)
    g = np.nansum(w * np.where(m, G, 0), 0) / s
    k = m.sum(0)
    Q = (w * (np.where(m, G, 0) - g) ** 2).sum(0)
    se = np.sqrt(1 / s)
    return (
        g,
        se,
        k,
        np.where(k > 1, np.clip((Q - (k - 1)) / np.where(Q > 0, Q, 1), 0, 1), np.nan),
        2 * norm.sf(np.abs(g / se)),
    )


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
