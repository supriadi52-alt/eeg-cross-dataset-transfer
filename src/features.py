"""Step 3. EEG features per recording (4 s windows, 0.25 Hz resolution, GPU) -> features_<task>.npz.

Usage: python features.py pd dep sz ad"""

import numpy as np, torch, sys, warnings
from fooof import FOOOF
from joblib import Parallel, delayed

warnings.filterwarnings("ignore")
T = torch
dev = "cuda"
BANDS = [(1, 4), (4, 8), (8, 13), (13, 30), (30, 45)]
NP = ["delta", "theta", "alpha", "beta", "gamma"]
PAIRS = [
    ("Fp1", "Fp2"),
    ("F7", "F8"),
    ("F3", "F4"),
    ("T7", "T8"),
    ("C3", "C4"),
    ("P7", "P8"),
    ("P3", "P4"),
    ("O1", "O2"),
]
f = np.arange(501) * 0.25
ip = [np.where((f >= a) & (f < b))[0] for a, b in BANDS]
ib = [np.where((f >= a) & (f < a + 1))[0] for a in range(1, 45)]
hn = T.hann_window(1000, periodic=False, device=dev)


def sampen(x, m=2, r=0.2):
    """Sample entropy, m = 2, r = 0.2 SD of the window."""
    B, N = x.shape
    x = x / x.std(1, keepdim=True)
    n = N - m
    d = (x[:, :, None] - x[:, None, :]).abs() <= r
    a = d[:, :n, :n] & d[:, 1 : n + 1, 1 : n + 1]
    b = a.sum((1, 2)) - n
    c = (a & d[:, 2 : n + 2, 2 : n + 2]).sum((1, 2)) - n
    return T.where(
        (c > 0) & (b > 0), -T.log(c.double() / b.double()), T.full((B,), float("nan"), device=x.device, dtype=T.double)
    )


def aperiodic_fit(p):
    try:
        m = FOOOF(peak_width_limits=(1, 8), max_n_peaks=6, min_peak_height=0.05, verbose=False)
        m.fit(f, np.maximum(p, 1e-12), (1, 45))
        o, e = m.aperiodic_params_
        q = [k for k in m.peak_params_ if 7 <= k[0] <= 13]
        return (o, e, max(q, key=lambda k: k[1])[0] if q else np.nan)
    except Exception:
        return (np.nan, np.nan, np.nan)


def feature_names(ch):
    n = []
    iu = np.triu_indices(len(ch), 1)
    pr = [f"{ch[a]}-{ch[b]}" for a, b in zip(*iu)]
    ps = [(a, b) for a, b in PAIRS if a in ch]
    for k in ("abs", "rel"):
        n += [(k, c, str(b)) for c in ch for b in range(1, 45)]
    n += [(k, c, "") for k in ("offset", "exponent", "apf") for c in ch]
    n += [(k, p, b) for k in ("corr", "wpli") for b in NP for p in pr]
    n += (
        [("var", c, b) for b in NP for c in ch]
        + [(k, c, "") for k in ("sampen", "activity", "mobility", "complexity") for c in ch]
        + [("asym", f"{a}-{b}", q) for q in NP for a, b in ps]
    )
    return n


@T.no_grad()
def process_one(x, sd, ch, process_short):
    x = T.as_tensor(x.astype("f4"), device=dev)
    W, K, N = x.shape
    iu = T.triu_indices(K, K, 1, device=dev)
    F = T.fft.rfft((x - x.mean(-1, keepdim=True)) * hn)
    P = F.abs() ** 2 * 2 / (250 * (hn**2).sum())
    s2 = T.as_tensor(sd**2, device=dev).float()
    pm = P.mean(0)
    pb = T.stack([pm[:, i].mean(1) for i in ib], 1)
    Pa = pm * s2[:, None]
    o = [T.log10(pb * s2[:, None]).ravel(), T.log10(pb / pb.sum(1, keepdim=True)).ravel()]
    R, V = ([], [])
    for i in ip:
        A = F[..., i]
        C = T.einsum("wcf,wdf->cd", A, A.conj()).real
        d = C.diagonal().sqrt()
        R.append(T.atanh((C / d[:, None] / d[None]).clamp(-0.9999, 0.9999))[iu[0], iu[1]])
        if process_short:
            V.append(T.full((iu.shape[1],), float("nan"), device=dev))
        else:
            I = (A[:, iu[0]] * A[:, iu[1]].conj()).imag
            s = I.sum(0)
            a = I.abs().sum(0)
            q = (I**2).sum(0)
            V.append(((s**2 - q) / (a**2 - q)).mean(-1))
    rb = T.stack([P[..., i].sum(-1) for i in ip], -1)
    rb = T.log10(rb / rb.sum(-1, keepdim=True))
    va = rb.std(0).T.ravel() if not process_short else T.full((5 * K,), float("nan"), device=dev)
    se = T.cat([sampen(q) for q in x.reshape(W * K, N).split(192)]).reshape(W, K).nanmean(0).float()
    d1 = x.diff(dim=-1)
    d2 = d1.diff(dim=-1)
    v0, v1, v2 = (x.var(-1), d1.var(-1), d2.var(-1))
    mo = (v1 / v0).sqrt()
    co = (v2 / v1).sqrt() / mo
    lb = T.stack([T.log10(Pa[:, i].sum(1)) for i in ip])
    as_ = T.stack([lb[b, ch.index(r)] - lb[b, ch.index(l)] for b in range(5) for l, r in PAIRS if l in ch])
    return (
        [a.cpu().numpy() for a in o],
        Pa.cpu().numpy(),
        [a.cpu().numpy() for a in (T.cat(R), T.cat(V), va, se, T.log10(v0.mean(0) * s2), mo.mean(0), co.mean(0), as_)],
    )


if __name__ == "__main__":
    for task in sys.argv[1:]:
        z = np.load(f"data_{task}.npz")
        X, g, ch = (z["X"], z["g"], list(z["ch"]))
        K = len(ch)
        si, sd = (z["si"], z["sd"])
        b = np.searchsorted(g, si)
        e = np.searchsorted(g, si, side="right")
        assert (np.diff(g) >= 0).all()
        O = [process_one(X[a:c], s, ch, c - a < 4) for a, c, s in zip(b, e, sd)]
        J = Parallel(24)((delayed(aperiodic_fit)(p) for o in O for p in o[1]))
        J = np.array(J).reshape(len(O), K, 3)
        D = np.stack([np.concatenate([*o[0], j[:, 0], j[:, 1], j[:, 2], *o[2]]) for o, j in zip(O, J)]).astype("f4")
        n = feature_names(ch)
        assert D.shape[1] == len(n), (D.shape, len(n))
        np.savez(f"features_{task}.npz", D=D, id=si, names=np.array(n))
        print(
            task,
            D.shape,
            "nan",
            {
                k: round(float(np.isnan(D[:, [a[0] == k for a in n]]).mean()), 3)
                for k in dict.fromkeys((a[0] for a in n))
            },
            flush=True,
        )
