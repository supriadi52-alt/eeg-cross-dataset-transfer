"""Step 2. Joins the recordings of a disorder -> data_<task>.npz and persons.csv.

Keeps the channels shared by the datasets of the disorder, repeats the common average and standardises each channel within the recording.
Tasks: pd (Parkinson), dep (depression), sz (schizophrenia), ad (Alzheimer). The sex codes of BrainLat (0/1) are not explained by the
provider and are kept as "a" and "b"; their direction does not matter for the adjustment."""

import numpy as np, pandas as pd, os, re, sys, warnings

warnings.filterwarnings("ignore")
from config import DATA

R = str(DATA) + "/"
C = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
CH = dict(
    pd=C, dep=C, sz=[c for c in C if c not in ("Fp1", "Fp2", "Fz")], ad=[c for c in C if c not in ("Fz", "Cz", "Pz")]
)
L = pd.read_csv("recordings.csv", dtype={"sub": str})
L["sex"] = L.sex.fillna("")
t = pd.read_csv(R + "ds003478/participants.tsv", sep="\t").set_index("participant_id").sex
i = L.ds == "ds003478"
L.loc[i, "sex"] = [{1.0: "F", 2.0: "M"}.get(t[s], "") for s in L["sub"][i]]
t = pd.read_excel(R + "EDRA/EDRA_information_EEG.xls").iloc[:, :5]
t = t[pd.to_numeric(t.Subjects, errors="coerce").notna()]
t.index = t.Subjects.astype(int)
i = L.ds == "EDRA"
for a in L.index[i]:
    s = int(re.search("/(\\d+)-", L["sub"][a]).group(1))
    assert (t.Group[s] == "HSG") == (L.y[a] == 1)
    L.loc[a, "age"], L.loc[a, "sex"] = (float(t.Age[s]), t.Gender[s])
B = (
    pd.concat(
        [
            pd.read_csv(R + f"BrainLat/{d}/Demographics_{k}_EEG_data.csv").assign(k=k)
            for d, k in (("1_AD", "AD"), ("5_HC", "HC"))
        ]
    )
    .drop_duplicates("id EEG")
    .set_index("id EEG")
)
for a in L.index[L.ds == "BrainLat"]:
    s = L["sub"][a].split("_")[0]
    if s in B.index:
        L.loc[a, "age"] = pd.to_numeric(B.Age[s], errors="coerce")
        v = pd.to_numeric(B.sex[s], errors="coerce")
        L.loc[a, "sex"] = {0.0: "a", 1.0: "b"}.get(v, "")
L["nw"] = 0
bad = []
for task in ("pd", "dep", "sz", "ad"):
    X, g, sd = ([], [], [])
    q = L[L.task == task]
    for i in q.index:
        f = f"clean/{i:04d}.npz"
        if not os.path.exists(f):
            bad.append((L.ds[i], L["sub"][i], L.condition[i], "no file"))
            continue
        z = np.load(f)
        ch = list(z["ch"])
        x = z["X"][:, [ch.index(c) for c in CH[task]]].astype("f8")
        x = x - x.mean(1, keepdims=True)
        x = x - x.mean((0, 2))[None, :, None]
        s = x.std((0, 2))
        if not np.isfinite(x).all() or (s < 0.001).any():
            bad.append((L.ds[i], L["sub"][i], L.condition[i], "flat channel"))
            continue
        X.append((x / s[:, None]).astype("f2"))
        g += [i] * len(x)
        sd.append((i, s))
        L.loc[i, "nw"] = len(x)
    np.savez(
        f"data_{task}.npz",
        X=np.concatenate(X),
        g=np.array(g),
        ch=CH[task],
        si=np.array([a for a, _ in sd]),
        sd=np.stack([b for _, b in sd]),
    )
    print(task, len(g), "windows", len(sd), "recordings", flush=True)
L.to_csv("persons.csv", index_label="id")
print("NOT USED", bad)
u = L[(L.condition != "x") & (L.nw > 0)]
print(
    u.groupby(["task", "ds", "condition", "y"])
    .agg(
        n=("nw", "size"),
        windows=("nw", "median"),
        age=("age", "mean"),
        n_age=("age", "count"),
        jk=("sex", lambda s: (s != "").sum()),
    )
    .round(1)
    .to_string()
)
