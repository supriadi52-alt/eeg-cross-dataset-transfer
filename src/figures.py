"""Figures 2 to 6 of the article and figure A1 (appendix), drawn from the files in results/. Optional argument: output folder."""

import json, sys
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "figures"
WIDTH = 6.02
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 7.5, "axes.titlesize": 8, "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "legend.frameon": False, "axes.linewidth": 0.8})
NAMES = dict(pd="Parkinson's", ad="Alzheimer's", sz="Schizophrenia", dep="Depression")
MODELS = dict(SVM="SVM", TS="Tangent space", EEGNet="EEGNet", Conformer="Conformer", Medformer="Medformer", LaBraM="LaBraM")
GROUPS = {"Spectral": (["abs", "rel", "offset", "exponent", "apf"], "SVM-spectral"), "Inter-channel": (["corr", "wpli"], "SVM-interchannel"),
          "Time and\ncomplexity": (["var", "sampen", "activity", "mobility", "complexity"], "SVM-time"), "Asymmetry": (["asym"], "SVM-asymmetry"), "All": (None, "SVM")}
FEATURES = ["Delta power", "Theta power", "Alpha power", "Beta power", "Gamma power", "Alpha peak frequency", "Aperiodic exponent", "Sample entropy", "Hjorth complexity"]
DATASET = dict(TDBRAIN_PD="TDBRAIN", TURKU="Turku")
J = json.load(open(RES / "feature_summary.json"))
T = pd.read_csv(RES / "transfer_per_dataset.csv")
Y = np.arange(9)[::-1]


def figure2():
    S = pd.read_csv(RES / "transfer_disorder_means.csv").set_index(["task", "model", "setting"]).balanced_accuracy
    fig, ax = plt.subplots(1, 4, figsize=(WIDTH, 2.5), sharey=True, layout="constrained")
    for a, t, l in zip(ax, NAMES, "abcd"):
        for (m, n), c, k in zip(MODELS.items(), ["#1b1b1b", "#7f7f7f", "#0072B2", "#56B4E9", "#D55E00", "#E69F00"], "os^DvP"):
            a.plot([0, 1, 2], [S[t, m, s] for s in ("within", "matched", "transfer")], color=c, marker=k, ms=4, lw=1.1, label=n)
        a.axhline(50, color="#555555", ls="--", lw=0.9)
        a.set_xticks([0, 1, 2], ["Within", "Matched\nsize", "All\npersons"], fontsize=7)
        a.set(xlim=(-0.3, 2.3), ylim=(40, 83), title=f"({l}) {NAMES[t]}")
        a.grid(axis="y", color="#e6e6e6", lw=0.6)
        a.set_axisbelow(True)
    ax[0].set_ylabel("Balanced accuracy (%)")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=6, fontsize=7, columnspacing=1.2)
    fig.savefig(OUT / "fig2_transfer.pdf")


def figure3():
    F = pd.read_csv(RES / "feature_effects.csv", low_memory=False)
    A = T[T.setting == "transfer"].groupby(["task", "model"]).balanced_accuracy.mean()
    F["significant"] = F.sig.astype(str) == "True"
    F["same"] = F.significant & (F.n_same_direction == F.n_datasets)
    fig, ax = plt.subplots(2, 4, figsize=(WIDTH, 4.3), layout="constrained", sharey=True)
    y = np.arange(len(GROUPS))[::-1]
    for j, t in enumerate(NAMES):
        f = F[(F.task == t) & F.p.notna()]
        n = np.array([(lambda q: (q.significant.sum(), q.same.sum(), len(q)))(f if g is None else f[f.feature.isin(g)]) for g, _ in GROUPS.values()])
        acc = [A[t, m] for _, m in GROUPS.values()]
        a, b = ax[:, j]
        a.barh(y, 100 * n[:, 0] / n[:, 2], 0.62, color="#A6C8E4", ec="black", lw=0.7, label="Significant")
        a.barh(y, 100 * n[:, 1] / n[:, 2], 0.62, color="#1F5F9E", ec="black", lw=0.7, label="Significant, same direction in all datasets")
        for i, r in zip(y, n):
            a.text(100 * r[0] / r[2] + 3, i, f"{r[0]} | {r[1]}", va="center", fontsize=7)
        a.set(xlim=(0, 108), xticks=[0, 50, 100], xlabel="Features (%)", title=f"({'abcd'[j]}) {NAMES[t]}")
        b.barh(y, acc, 0.62, color="#F0B27A", ec="black", lw=0.7)
        b.axvline(50, color="black", lw=1, ls="--")
        for i, v in zip(y, acc):
            b.text(max(v, 50) + 3, i, f"{v:.1f}", va="center", fontsize=7)
        b.set(xlim=(0, 108), xticks=[0, 50, 100], xlabel="Balanced accuracy (%)", title=f"({'efgh'[j]}) {NAMES[t]}")
    ax[0, 0].set_yticks(y, list(GROUPS))
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=2, fontsize=7)
    fig.savefig(OUT / "fig3_groups.pdf")


def figure4():
    colours = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
    lines = ["-", "--", "-.", ":", (0, (5, 1, 1, 1, 1, 1)), (0, (1, 1))]
    f = np.arange(1, 45) + 0.5
    F = pd.read_csv(RES / "feature_effects.csv", low_memory=False)
    true = lambda x: x.astype(str) == "True"
    F = F[F.feature == "rel"].assign(Hz=lambda q: q.band.astype(int), significant=lambda q: true(q.sig) * np.sign(q.g_average))
    F["remaining"] = F.significant * true(F.persists_age_sex) * true(F.persists_eye) * ((F.task != "pd") | true(F.persists_OFF))
    shades = ["#1F5F9E", "#A6C8E4", "#FFFFFF", "#F4B9A0", "#B2332B"]
    fig, ax = plt.subplots(3, 4, figsize=(WIDTH, 5.5), layout="constrained", gridspec_kw=dict(height_ratios=[1, 0.17, 1.25]))
    for j, t in enumerate(NAMES):
        v = {k: np.array(x, float) if k not in ("ds", "names", "ds_eye") else x for k, x in J[t].items()}
        a, c_, b = ax[:, j]
        M = F[F.task == t].groupby("Hz")[["significant", "remaining"]].mean().T.to_numpy() * 100
        M = np.select([M <= -50, M < 0, M == 0, M < 50], [0, 1, 2, 3], 4)
        c_.imshow(M, aspect="auto", cmap=ListedColormap(shades), vmin=-0.5, vmax=4.5, extent=(1, 45, 2, 0), interpolation="nearest")
        c_.axhline(1, color="#888888", lw=0.5)
        c_.set(xticks=[4, 13, 30, 45], xlabel="Frequency (Hz)", yticks=[0.5, 1.5], yticklabels=["Significant", "After tests"] if j == 0 else ["", ""])
        c_.spines[["top", "right"]].set_visible(True)
        H = []
        for i, d in enumerate(v["ds"]):
            H += a.plot(f, v["curve"][i], color=colours[i], ls=lines[i], lw=0.9, marker="os^DvP"[i], markevery=(3 + 2 * i, 14), ms=2.8, mfc="none", mew=0.7, label=DATASET.get(d, d))
            b.scatter(v["g"][i], Y + 0.12, s=11, facecolors="none", edgecolors=colours[i], linewidths=0.8, marker="os^DvP"[i])
        c, s = v["curve_pooled"], v["curve_se"]
        a.fill_between(f, c - 1.96 * s, c + 1.96 * s, color="k", alpha=0.18, lw=0)
        H += a.plot(f, c, color="k", lw=1.6, label="Average")
        a.axhline(0, color="#888888", lw=0.7)
        a.set(xlim=(1, 45), xticks=[4, 13, 30, 45], ylim=(-1.8, 3.0), yticks=[-1, 0, 1, 2, 3], xticklabels=[], title=f"({'abcd'[j]}) {NAMES[t]}")
        b.errorbar(v["gp"], Y - 0.27, xerr=1.96 * v["sep"], fmt="D", ms=2.6, color="k", lw=1.1)
        b.axvline(0, color="#888888", lw=0.7)
        b.set_yticks(Y, FEATURES if j == 0 else [""] * 9)
        b.set(xlim=(-2.2, 3.3), xticks=[-2, 0, 2], ylim=(-0.7, 8.6), xlabel="Hedges' g", title=f"({'efgh'[j]}) {NAMES[t]}")
        b.grid(axis="x", color="#e9e9e9", lw=0.6)
        b.set_axisbelow(True)
        if j:
            a.set_yticklabels([])
        b.legend(handles=H, loc="upper center", bbox_to_anchor=(0.47, -0.27), ncols=2, fontsize=6.5, handlelength=1.2, columnspacing=0.4, handletextpad=0.25, labelspacing=0.2, borderaxespad=0)
    ax[0, 0].set_ylabel("Hedges' g")
    names = ["Lower in patients, at least half of the channels", "Lower, fewer channels", "", "Higher, fewer channels", "Higher in patients, at least half of the channels"]
    fig.legend(handles=[Patch(fc=shades[k], ec="#555555", lw=0.5, label=names[k]) for k in (4, 3, 0, 1)], loc="outside upper center", ncols=2, fontsize=6.8, handlelength=1.4)
    fig.savefig(OUT / "fig4_features.pdf")


def figure5():
    fig, ax = plt.subplots(2, 5, figsize=(WIDTH, 4.5), layout="constrained", sharey=True)
    kinds = dict(age="#D55E00", medication="#0072B2", other_eye="#009E73")
    panels = [("age", t) for t in NAMES] + [("medication", "pd")] + [("other_eye", t) for t in NAMES]
    H = {}
    for a, (k, t), l in zip([*ax[0], *ax[1, :4]], panels, "abcdefghi"):
        d = np.array(J[t][k], float)
        h1 = a.errorbar(d[0], Y + 0.17, xerr=1.96 * d[1], fmt="o", ms=3, color="k", lw=0.9)
        h2 = a.errorbar(d[2], Y - 0.17, xerr=1.96 * d[3], fmt="s", ms=3, color=kinds[k], mfc="white", lw=0.9)
        H[k] = (h1, h2)
        a.axvline(0, color="#888888", lw=0.7)
        wide = k == "other_eye" and t == "ad"
        a.set(xlim=(-2.2, 3.9) if wide else (-2.0, 2.4), xticks=[-2, 0, 2], ylim=(-0.6, 8.6), xlabel="Hedges' g")
        a.set_title(f"({l}) {NAMES[t]}", fontsize=7)
        a.grid(axis="x", color="#e9e9e9", lw=0.6)
        a.set_axisbelow(True)
    ax[0, 0].set_yticks(Y, FEATURES)
    L = ax[1, 4]
    L.axis("off")
    text = dict(age=("Age, sex (a)–(d)", "Unadjusted", "Adjusted"), medication=("Medication (e)", "ON", "OFF"), other_eye=("Eye state (f)–(i)", "Main", "Other"))
    for i, (k, y) in enumerate(zip(text, (0.98, 0.66, 0.34))):
        g = L.legend(H[k], text[k][1:], loc="upper left", bbox_to_anchor=(-0.2, y), title=text[k][0], title_fontsize=6.8, fontsize=6.8, alignment="left", borderaxespad=0, handletextpad=0.4)
        if i < 2:
            L.add_artist(g)
    fig.savefig(OUT / "fig5_factors.pdf")


def figure6():
    B = pd.read_csv(RES / "transfer_factors.csv")
    w = T[(T.setting == "within") & T.model.isin(MODELS)].groupby(["task", "test_dataset"]).balanced_accuracy.mean()
    B["within"] = [w[a, b] for a, b in zip(B.t, B.d)]
    fig, ax = plt.subplots(1, 2, figsize=(WIDTH, 2.6), sharey=True, layout="constrained")
    for a, c, x, l in ((ax[0], "agreement", "Agreement of feature effects (correlation)", "a"), (ax[1], "within", "Balanced accuracy within the test dataset (%)", "b")):
        for (t, n), m, k in zip(NAMES.items(), "os^D", ["#0072B2", "#009E73", "#D55E00", "#6B6B6B"]):
            a.scatter(B[B.t == t][c], B[B.t == t].transfer_acc, color=k, marker=m, s=22, label=n)
        a.axhline(50, color="#888888", ls="--", lw=0.8)
        a.set(xlabel=x, title=f"({l}) Spearman correlation {spearmanr(B[c], B.transfer_acc)[0]:.2f}", ylim=(45, 85))
        a.margins(x=0.08)
    ax[0].set_ylabel("Balanced accuracy on the\nunseen dataset (%)")
    fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncols=4, fontsize=7)
    fig.savefig(OUT / "fig6_relation.pdf")
    R = B.assign(**{c: B[c] - B.groupby("t")[c].transform("mean") for c in ("agreement", "within", "transfer_acc")})
    for c in ("agreement", "within"):
        print(c, "all: rho %.2f p %.4f" % spearmanr(B[c], B.transfer_acc), "| disorder mean removed: rho %.2f p %.3f" % spearmanr(R[c], R.transfer_acc))
    print(B.groupby("t")[["agreement", "within", "transfer_acc"]].mean().round(2))


def figureA1():
    S = pd.read_csv(RES / "spectra_groups.csv")
    S = S[(S.f >= 1) & (S.f <= 45)]
    fig, ax = plt.subplots(5, 4, figsize=(WIDTH, 6.6), layout="constrained", sharex=True)
    for a, (t, d) in zip(ax.flat, [(t, d) for t in NAMES for d in J[t]["ds"]]):
        for y, c, l, n in ((0, "#444444", "-", "Controls"), (1, "#D55E00", (0, (4, 1.2)), "Patients")):
            q = S[(S.task == t) & (S.ds == d) & (S.y == y)]
            e = 1.96 * q.sd / np.sqrt(q.n)
            a.fill_between(q.f, 10 * (q["mean"] - e), 10 * (q["mean"] + e), color=c, alpha=0.2, lw=0)
            a.plot(q.f, 10 * q["mean"], color=c, ls=l, lw=1, label=n)
        a.set_title(f"{DATASET.get(d, d)} ({NAMES[t]})", fontsize=6.5)
        a.set_xticks([1, 15, 30, 45])
    fig.supxlabel("Frequency (Hz)", fontsize=8)
    fig.supylabel("Relative power (dB)", fontsize=8)
    for a in ax[4, 2:]:
        a.axis("off")
    for a in ax[3, 2:]:
        a.tick_params(labelbottom=True)
    ax[4, 2].legend(*ax[0, 0].get_legend_handles_labels(), loc="center left", fontsize=7.5)
    fig.savefig(OUT / "figA1_spectra.pdf")


for f in (figure2, figure3, figure4, figure5, figure6, figureA1):
    f()
