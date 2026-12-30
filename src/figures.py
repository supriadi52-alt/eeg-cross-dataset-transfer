"""Figures 2 and 3 of the article, drawn from the files in results/."""

import sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 7.5, "axes.titlesize": 8, "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "legend.frameon": False, "axes.linewidth": 0.8})
NAMES = dict(pd="Parkinson's", ad="Alzheimer's", sz="Schizophrenia", dep="Depression")
MAJORITY = dict(pd=61.1, ad=61.7, sz=51.6, dep=54.3)  # mean share of the larger group, table 2
MODELS = dict(SVM="SVM", TS="Tangent space", EEGNet="EEGNet", Conformer="Conformer", Medformer="Medformer", LaBraM="LaBraM")
GROUPS = {"Spectral": (["abs", "rel", "offset", "exponent", "apf"], "SVM-spectral"), "Inter-channel": (["corr", "wpli"], "SVM-interchannel"),
          "Time and\ncomplexity": (["var", "sampen", "activity", "mobility", "complexity"], "SVM-time"), "Asymmetry": (["asym"], "SVM-asymmetry"), "All": (None, "SVM")}


def figure2():
    S = pd.read_csv(ROOT / "results/transfer_disorder_means.csv").set_index(["task", "model", "setting"]).accuracy
    fig, ax = plt.subplots(1, 4, figsize=(6.02, 2.5), sharey=True, layout="constrained")
    for a, t, l in zip(ax, NAMES, "abcd"):
        for (m, n), c, k in zip(MODELS.items(), ["#1b1b1b", "#7f7f7f", "#0072B2", "#56B4E9", "#D55E00", "#E69F00"], "os^DvP"):
            a.plot([0, 1, 2], [S[t, m, s] for s in ("within", "matched", "transfer")], color=c, marker=k, ms=4, lw=1.1, label=n)
        a.axhline(MAJORITY[t], color="#555555", ls="--", lw=0.9, label="Majority class")
        a.set_xticks([0, 1, 2], ["Within", "Matched\nsize", "All\npersons"], fontsize=7)
        a.set(xlim=(-0.3, 2.3), ylim=(40, 87), title=f"({l}) {NAMES[t]}")
        a.grid(axis="y", color="#e6e6e6", lw=0.6)
        a.set_axisbelow(True)
    ax[0].set_ylabel("Accuracy (%)")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=4, fontsize=7)
    fig.savefig(OUT / "fig2_transfer.pdf")


def figure3():
    F = pd.read_csv(ROOT / "results/feature_effects.csv", low_memory=False)
    T = pd.read_csv(ROOT / "results/transfer_per_dataset.csv")
    T = T[T.setting == "transfer"].groupby(["task", "model"]).accuracy.mean()
    F["significant"] = F.sig.astype(str) == "True"
    F["same"] = F.significant & (F.n_same_direction == F.n_datasets)
    fig, ax = plt.subplots(2, 4, figsize=(6.02, 4.3), layout="constrained", sharey=True)
    y = np.arange(len(GROUPS))[::-1]
    for j, t in enumerate(NAMES):
        f = F[(F.task == t) & F.p.notna()]
        n = np.array([(lambda q: (q.significant.sum(), q.same.sum(), len(q)))(f if g is None else f[f.feature.isin(g)]) for g, _ in GROUPS.values()])
        acc = [T[t, m] for _, m in GROUPS.values()]
        a, b = ax[:, j]
        a.barh(y, 100 * n[:, 0] / n[:, 2], 0.62, color="#A6C8E4", ec="black", lw=0.7, label="Significant")
        a.barh(y, 100 * n[:, 1] / n[:, 2], 0.62, color="#1F5F9E", ec="black", lw=0.7, label="Significant, same direction in all datasets")
        for i, r in zip(y, n):
            a.text(100 * r[0] / r[2] + 3, i, f"{r[0]} | {r[1]}", va="center", fontsize=7)
        a.set(xlim=(0, 108), xticks=[0, 50, 100], xlabel="Features (%)", title=f"({'abcd'[j]}) {NAMES[t]}")
        b.barh(y, acc, 0.62, color="#F0B27A", ec="black", lw=0.7)
        line = b.axvline(MAJORITY[t], color="black", lw=1, ls="--")
        for i, v in zip(y, acc):
            b.text(max(v, MAJORITY[t]) + 3, i, f"{v:.1f}", va="center", fontsize=7)
        b.set(xlim=(0, 108), xticks=[0, 50, 100], xlabel="Accuracy (%)", title=f"({'efgh'[j]}) {NAMES[t]}")
    ax[0, 0].set_yticks(y, list(GROUPS))
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h + [line], l + ["Majority class"], loc="outside upper center", ncols=3, fontsize=7)
    fig.savefig(OUT / "fig3_groups.pdf")


figure2()
figure3()
