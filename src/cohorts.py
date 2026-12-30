"""Participants, labels and raw signals of the 18 dataset entries.

Only signals, labels, age and sex are read. The EDF headers of HUSM hold personal data; none of these fields is read."""

import glob, hashlib, os, re, zipfile, h5py, mne, numpy as np, pandas as pd, scipy.io as sio
from collections import Counter
from pathlib import Path
from config import DATA as R

mne.set_log_level("ERROR")
C = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz", "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
UP = [c.upper() for c in C]
C16 = [c for c in C if c not in ("Fp1", "Fp2", "Fz")]
MSU = ["F7", "F3", "F4", "F8", "T7", "C3", "Cz", "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
AP = [c for c in C if c not in ("Fz", "Cz", "Pz")]
M = mne.channels.make_standard_montage("standard_1005")
NM = {c.upper(): c for c in M.ch_names}
OLD_NAMES = {"T7": "T3", "T8": "T4", "P7": "T5", "P8": "T6"}
BS = dict(zip(C, "C29 C16 D7 C32 C21 C10 C7 D23 D19 A1 B22 B26 D31 A7 A4 B4 B11 A16 A29".split()))
_e = pd.read_csv(R / "ds003478/sub-001/eeg/sub-001_task-Rest_run-01_events.tsv", sep="\t")
EVENT_CODES = {
    k: set(_e[_e.trial_type.astype(str).str.startswith(n)].value.astype(str).str.strip())
    for k, n in (("main", "Eyes Closed"), ("other_eye", "Eyes Open"))
}
ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
RZ = R / "Schizophrenia Racz"
AS = R / "ASEEG"
EGI = dict(
    FP1=22,
    FP2=9,
    F7=33,
    F3=24,
    FZ=11,
    F4=124,
    F8=122,
    T7=45,
    C3=36,
    CZ=129,
    C4=104,
    T8=108,
    P7=58,
    P3=52,
    PZ=62,
    P4=92,
    P8=96,
    O1=70,
    O2=83,
)


def canonical_channel(name: str) -> str:
    s = re.split("[-\\s_]", str(name).upper().replace("EEG", "").strip())[0]
    return ALIASES.get(s, s)


def list_tdbrain(root: str, participants: str) -> tuple[dict, dict, pd.DataFrame]:
    """Session 1 of the TDBRAIN participants whose formal diagnosis is MDD or HEALTHY."""
    pt = pd.read_excel(participants)
    pt.columns = [str(c).strip() for c in pt.columns]
    low = {c.lower(): c for c in pt.columns}
    sid_col = next((low[k] for k in ("participant_id", "participants_id", "tdbrain_id") if k in low))
    dx_col = next((low[k] for k in ("formal_status", "formal dx", "formal_dx") if k in low))
    pt = pt.rename(columns={sid_col: "subject", dx_col: "status"})
    pt["subject"] = pt.subject.astype(str).str.strip().map(lambda s: s if s.startswith("sub-") else f"sub-{s}")
    pt["status"] = pt.status.astype(str).str.strip().str.upper()
    if "sessID" in pt:
        pt = pt[pd.to_numeric(pt.sessID, errors="coerce").fillna(1) == 1]
    pt = pt.drop_duplicates("subject")
    pt = pt[pt.status.isin(["MDD", "HEALTHY"])].sort_values("subject")
    low = {c.lower(): c for c in pt.columns}
    age = pd.to_numeric(pt[low["age"]].astype(str).str.replace(",", "."), errors="coerce") if "age" in low else np.nan
    sex_col = next((low[k] for k in ("gender", "sex") if k in low), None)
    sex = pd.to_numeric(pt[sex_col], errors="coerce") if sex_col else np.nan
    demo = pd.DataFrame({"age": age, "sex": sex}).set_index(pt.subject)
    labels = dict(zip(pt.subject, (pt.status == "MDD").astype(int)))
    files = {}
    for c in ("EC", "EO"):
        files[c] = {}
        for s in pt.subject:
            hits = [
                p
                for p in glob.glob(os.path.join(root, s, "ses-1", "eeg", f"{s}_ses-1_task-rest{c}_eeg.*"))
                if p.endswith((".bdf", ".edf", ".set", ".vhdr"))
            ]
            if hits:
                files[c][s] = hits[0]
    return (labels, files, demo)


def list_husm(root: str) -> tuple[dict, dict, pd.DataFrame]:
    """HUSM recordings per condition; run 1 when a condition has several runs."""
    cand = {c: {} for c in ("EC", "EO")}
    for r, _, fs in os.walk(root):
        if "derivatives" in r:
            continue
        for f in fs:
            if not f.lower().endswith((".edf", ".bdf", ".set", ".vhdr", ".fif")):
                continue
            b = f.upper()
            mb = re.search("SUB-(H|MDD)S(\\d+)_TASK-EYES(CLOSED|OPEN)(?:_RUN-(\\d+))?_EEG\\.", b)
            m = re.search("(?:^|[^A-Z])(H|MDD)\\s*_?S\\s*(\\d+)\\s*_?(EC|EO)", b)
            if mb:
                key, cond, run = (
                    f"{mb.group(1)}_S{int(mb.group(2))}",
                    "EC" if mb.group(3) == "CLOSED" else "EO",
                    int(mb.group(4) or 1),
                )
            elif m:
                key, cond, run = (f"{m.group(1)}_S{int(m.group(2))}", m.group(3), 1)
            else:
                continue
            cand[cond].setdefault(key, []).append((run, os.path.join(r, f)))
    files = {c: {k: sorted(v)[0][1] for k, v in cand[c].items()} for c in ("EC", "EO")}
    subjects = sorted(
        set(files["EC"]) | set(files["EO"]), key=lambda s: (0 if s.startswith("H_") else 1, int(s.split("_S")[1]))
    )
    labels = {s: int(s.startswith("MDD")) for s in subjects}
    demo = pd.DataFrame({"age": np.nan, "sex": np.nan}, index=subjects)
    return (labels, files, demo)


def parkinson_openneuro():
    """ds002778, ds003490 and ds004584."""
    L = []
    p = pd.read_csv(R / "ds002778/participants.tsv", sep="\t")
    for _, r in p.iterrows():
        s = r.participant_id
        pd_ = int("pd" in s)
        for ses, med in (("on", "ON"), ("off", "OFF")) if pd_ else (("hc", "-"),):
            L.append(
                (
                    "ds002778",
                    s,
                    pd_,
                    med,
                    r.age,
                    str(r.gender)[0],
                    R / f"ds002778/{s}/ses-{ses}/eeg/{s}_ses-{ses}_task-rest_eeg.bdf",
                )
            )
    p = pd.read_csv(R / "ds003490/participants.tsv", sep="\t")
    for _, r in p.iterrows():
        s = r.participant_id
        pd_ = int(r.Group == "PD")
        for k in (1, 2) if pd_ else (1,):
            L.append(
                (
                    "ds003490",
                    s,
                    pd_,
                    str(r[f"sess{k}_Med"]) if pd_ else "-",
                    r.age,
                    r.sex[0],
                    R / f"ds003490/{s}/ses-0{k}/eeg/{s}_ses-0{k}_task-Rest_eeg.set",
                )
            )
    p = pd.read_csv(R / "ds004584/participants.tsv", sep="\t")
    for _, r in p.iterrows():
        s = r.participant_id
        pd_ = int(r.GROUP == "PD")
        L.append(
            ("ds004584", s, pd_, "ON" if pd_ else "-", r.AGE, r.GENDER, R / f"ds004584/{s}/eeg/{s}_task-Rest_eeg.set")
        )
    return pd.DataFrame(L, columns=["ds", "sub", "y", "med", "age", "sex", "path"])


def parkinson_other():
    """ds007526 and Turku. Only id, group, age and sex are read from the Turku table."""
    L = []
    t = pd.read_csv(
        R / "ds007526/participants.tsv",
        sep="\t",
        encoding="utf-8-sig",
        usecols=["participant_id", "group", "age", "sex"],
    )
    L += [
        dict(
            ds="ds007526",
            sub=r.participant_id,
            y=int(r.group == "PD"),
            age=r.age,
            sex=str(r.sex),
            path=str(R / f"ds007526/{r.participant_id}/eeg/{r.participant_id}_task-rest_eeg.set"),
        )
        for r in t.itertuples()
    ]
    t = pd.read_excel(R / "TURKU_PD/InfoAboutParticipants.xlsx", usecols=["id", "PD group", "age", "sex_2"]).dropna(
        subset=["id", "PD group"]
    )
    L += [
        dict(
            ds="TURKU",
            sub=f"{int(a):02d}",
            y=int(b),
            age=c,
            sex="M" if d == 1 else "F",
            path=str(R / f"TURKU_PD/data/{int(a):02d}_eyesOpen.set"),
        )
        for a, b, c, d in t.itertuples(index=False)
    ]
    return pd.DataFrame(L)


def depression_modma_ds003478_edra():
    """ds003478: BDI >= 13 against BDI <= 7."""
    L = []
    t = pd.read_excel(glob.glob(str(R / "MODMA/*.xlsx"))[0]).set_index("subject id")
    for f in sorted(glob.glob(str(R / "MODMA/*.mat"))):
        i = int(Path(f).name[:8])
        L.append(("MODMA", int(str(t.loc[i, "type"]).strip() == "MDD"), f))
    t = pd.read_csv(R / "ds003478/participants.tsv", sep="\t")
    for _, r in t.iterrows():
        b = pd.to_numeric(r.BDI, errors="coerce")
        if b == b and (b >= 13 or b <= 7):
            L.append(
                (
                    "ds003478",
                    int(b >= 13),
                    str(R / f"ds003478/{r.participant_id}/eeg/{r.participant_id}_task-Rest_run-01_eeg.set"),
                )
            )
    for g, y in (("high26", 1), ("low24", 0)):
        L += [("EDRA", y, f) for f in sorted(glob.glob(str(R / f"EDRA/{g}/*.dat")))]
    return pd.DataFrame(L, columns="ds y path".split())


def schizophrenia_racz_aseeg():
    L = []
    t = (
        pd.read_excel(RZ / "schizophrenia_EI_dynamics_table.xlsx", sheet_name="Demographic")
        .drop_duplicates("code")
        .set_index("code")
    )
    md = {p: hashlib.md5(p.read_bytes()).hexdigest() for p in sorted(RZ.glob("*.dat"))}
    c = Counter(md.values())
    for p, h in md.items():
        k = p.stem.replace("_ec", "")
        r = t.loc[k] if k in t.index else None
        if r is None:
            print("not in the table:", k)
            continue
        L.append(
            (
                "Racz",
                k,
                int(k[4] == "0"),
                str(r.sex).strip().lower()[:1],
                r.age,
                str(p),
                c[h] == 1,
                "icd" if str(r.BNO).startswith("F") else str(r.BNO),
            )
        )
    for sh, y, g in ((0, 1, "sz"), (1, 0, "n")):
        for _, r in pd.read_excel(AS / "participants info.xlsx", sheet_name=sh).iterrows():
            i = int(re.sub("\\D", "", str(r["Subject ID"])))
            L.append(
                (
                    "ASEEG",
                    f"{g}{i}",
                    y,
                    str(r.Gender).strip().lower()[:1],
                    r.Age,
                    str(AS / ("sz_ec_raw_mat" if y else "normal_ec_raw_mat") / f"{g}{i}.mat"),
                    True,
                    "",
                )
            )
    return pd.DataFrame(L, columns="ds sub y sex age path unik icd".split())


def read_racz(r):
    s = Path(r.path)
    h = s.with_suffix(".dap").read_text(errors="replace")
    g = lambda k: int(re.search(k + "\\s*=\\s*(\\d+)", h).group(1))
    nc, n, fs = (g("NumChannels"), g("NumSamples"), g("SampleFreqHz"))
    assert g("NumTrials") == 1 and "SAMP" in h
    lab = []
    [
        lab.extend(b.strip().splitlines())
        for b in re.findall(
            "\\nLABELS\\S* START_LIST[^\\n]*\\n(.*?)\\nLABELS\\S* END_LIST",
            s.with_suffix(".rs3").read_text(errors="replace").replace("\r", ""),
            re.S,
        )
    ]
    lab = [x.strip().upper() for x in lab]
    x = np.fromfile(s, "<f4").reshape(-1, nc).T.astype(float)
    assert len(lab) == nc and x.shape[1] == n, (len(lab), nc, x.shape, n)
    lab = [ALIASES.get(c, c) for c in lab]
    return (x[[lab.index(c) for c in UP]], fs)


def read_modma_edra(r):
    if r.ds == "MODMA":
        m = sio.loadmat(r.path)
        k = [k for k in m if k[0] != "_" and m[k].ndim == 2 and (min(m[k].shape) == 129) and (max(m[k].shape) > 1000)][
            0
        ]
        x = m[k].astype(float)
        return (x[[EGI[c] - 1 for c in UP]], float(m["samplingRate"][0, 0]), None, 50)
    d = pd.read_csv(r.path, sep="\\s+")
    d.columns = [c.strip().upper() for c in d.columns]
    d["FP1"] = d[["AF7", "AF3", "FPZ"]].mean(axis=1)
    return (d[UP].to_numpy(float).T, 500.0, None, 50)


def spans(t, tail):
    """Blocks of consecutive event markers."""
    c = np.split(t, np.where(np.diff(t) > 5)[0] + 1)
    return [(q[0], q[-1] + tail) for q in c if len(q) and q[-1] - q[0] > 15]


def read_recording(ds, r):
    """-> signal (channel x sample, microvolt), sampling rate, spans in seconds or None, channel names, line frequency."""
    p = r.path
    if ds in ("TDBRAIN", "TDBRAIN_PD", "HUSM"):
        raw = mne.io.read_raw(p, preload=True)
        N = {}
        [N.setdefault(canonical_channel(c), c) for c in raw.ch_names]
        return (np.stack([raw.get_data(picks=[N[c]])[0] for c in UP]) * 1000000.0, raw.info["sfreq"], None, C, 50)
    if ds == "Racz":
        x, fs = read_racz(r)
        return (x, fs, None, C, 50)
    if ds == "ASEEG":
        if not h5py.is_hdf5(p):
            m = sio.loadmat(p)
            assert r.condition == "other_eye" and "eo_data" in m
            lab = [str(np.ravel(q)[0]).upper() for q in m["chanlabels"].ravel()]
            lab = [ALIASES.get(c, c) for c in lab]
            x = m["eo_data"].astype(float)
            return (x[[lab.index(c) for c in UP]], int(m["srate_out"][0, 0]), None, C, 50)
        with h5py.File(p) as f:
            k = [a for a in f if re.fullmatch("e[co]_data", a)][0]
            assert (k == "ec_data") == (r.condition == "main")
            x = f[k][()]
            fs = int(np.ravel(f["srate_out"][()])[0])
            lab = ["".join(map(chr, f[q][()].ravel())).upper() for q in f["chanlabels"][()].ravel()]
        x = (x if x.shape[0] < x.shape[1] else x.T).astype(float)
        lab = [ALIASES.get(c, c) for c in lab]
        return (x[[lab.index(c) for c in UP]], fs, None, C, 50)
    if ds == "MSU":
        return (np.loadtxt(p).reshape(16, -1).astype(float), 128.0, None, MSU, 50)
    if ds in ("MODMA", "EDRA"):
        x, fs, sp, ln = read_modma_edra(r)
        return (x, fs, sp, C, ln)
    if ds == "ds003478":
        raw = mne.io.read_raw(p, preload=True)
        N = {c.upper(): c for c in raw.ch_names}
        e = pd.read_csv(p.replace("_eeg.set", "_events.tsv"), sep="\t")
        t = np.sort(e[e.value.astype(str).str.strip().isin(EVENT_CODES[r.condition])].onset.to_numpy(float))
        return (
            np.stack([raw.get_data(picks=[N[c]])[0] for c in UP]) * 1000000.0,
            raw.info["sfreq"],
            spans(t, 0.5),
            C,
            60,
        )
    if ds == "BrainLat":
        raw = mne.io.read_raw_eeglab(p, preload=True)
        raw.set_eeg_reference("average", projection=False)
        return (raw.get_data(picks=[BS[c] for c in C]) * 1000000.0, raw.info["sfreq"], None, C, 50)
    if ds == "ds004504":
        raw = mne.io.read_raw_eeglab(p, preload=True)
        N = {c.upper(): c for c in raw.ch_names}
        return (
            raw.get_data(picks=[N.get(c.upper()) or N[OLD_NAMES[c]] for c in C]) * 1000000.0,
            raw.info["sfreq"],
            None,
            C,
            50,
        )
    raw = mne.io.read_raw(p, preload=True)
    raw.drop_channels(
        [
            c
            for c in raw.ch_names
            if c.upper() in ("X", "Y", "Z", "STATUS", "VREF") or c.upper().startswith(("EXG", "VEOG", "HEOG", "EOG"))
        ]
    )
    raw.set_channel_types({c: "eeg" for c in raw.ch_names})
    raw.rename_channels({c: NM[c.upper()] for c in raw.ch_names if c.upper() in NM})
    raw.drop_channels([c for c in raw.ch_names if c not in M.ch_names])
    raw.set_montage(M)
    flat = [c for c, v in zip(raw.ch_names, raw.get_data()) if v.std() < 1e-08]
    if flat:
        raw.info["bads"] = flat
        raw.interpolate_bads(reset_bads=True)
    a = {"ds004584": "Pz", "ds007526": "Cz"}.get(ds)
    if a:
        assert a not in raw.ch_names
        raw = mne.add_reference_channels(raw, a)
    sp = None
    if ds == "ds003490":
        e = pd.read_csv(p.replace("_eeg.set", "_events.tsv"), sep="\t")
        t = np.sort(
            e[
                e.trial_type.astype(str).str.startswith("Eyes Closed" if r.condition == "other_eye" else "Eyes Open")
            ].onset.to_numpy(float)
        )
        sp = spans(t, 1)
    return (raw.get_data(picks=C) * 1000000.0, raw.info["sfreq"], sp, C, 50 if ds in ("ds007526", "TURKU") else 60)


def list_recordings():
    """One row per recording. condition: main, OFF (medication) or other_eye."""
    L = []
    a = lambda *q: L.append(q)
    for r in parkinson_openneuro().itertuples():
        a("pd", r.ds, r.sub, int(r.y), "OFF" if r.med == "OFF" else "main", r.age, str(r.sex).upper()[:1], str(r.path))
        if r.ds == "ds003490" and r.med != "OFF":
            a("pd", r.ds, r.sub, int(r.y), "other_eye", r.age, str(r.sex).upper()[:1], str(r.path))
    for r in parkinson_other().itertuples():
        a("pd", r.ds, r.sub, int(r.y), "main", r.age, str(r.sex).upper()[:1], r.path)
    T = R / "TDBRAIN_Dataset_V3_2"
    xl = str(T / "TDBRAIN_participants_V3.2.xlsx")
    lab, f, dm = list_tdbrain(str(T), xl)
    sx = lambda v: {1: "M", 0: "F"}.get(v, "")
    for s in lab:
        for k, c in (("main", "EC"), ("other_eye", "EO")):
            if s in f["EC"] and s in f[c]:
                a("dep", "TDBRAIN", s, lab[s], k, dm.age[s], sx(dm.sex[s]), f[c][s])
    t = pd.read_excel(xl)
    t["s"] = t.TDBRAIN_ID.astype(str).str.strip().map(lambda s: s if s.startswith("sub-") else "sub-" + s)
    t = t[
        (pd.to_numeric(t.sessID, errors="coerce") == 1)
        & (t.indication.astype(str).str.strip().str.upper() == "PARKINSON")
    ].drop_duplicates("s")
    P = [(s, 1, float(str(g).replace(",", ".")), sx(pd.to_numeric(j))) for s, g, j in zip(t.s, t.age, t.gender)] + [
        (s, 0, dm.age[s], sx(dm.sex[s])) for s in lab if lab[s] == 0 and dm.age[s] >= 50
    ]
    for s, y, g, j in P:
        for k, c in (("main", "EO"), ("other_eye", "EC")):
            q = [
                p
                for p in glob.glob(str(T / s / f"ses-1/eeg/{s}_ses-1_task-rest{c}_eeg.*"))
                if p.endswith((".bdf", ".edf", ".set", ".vhdr"))
            ]
            if q:
                a("pd", "TDBRAIN_PD", s, y, k, g, j, q[0])
            else:
                print("no file", s, c)
    lab, f, _ = list_husm(str(R / "HUSM"))
    for s in lab:
        for k, c in (("main", "EC"), ("other_eye", "EO")):
            if s in f["EC"] and s in f[c]:
                a("dep", "HUSM", s, lab[s], k, np.nan, "", f[c][s])
    m = pd.read_excel(glob.glob(str(R / "MODMA/*.xlsx"))[0]).set_index("subject id")
    t = pd.read_csv(R / "ds003478/participants.tsv", sep="\t").set_index("participant_id")
    for r in depression_modma_ds003478_edra().itertuples():
        s = (
            Path(r.path).name[:8]
            if r.ds == "MODMA"
            else (
                Path(r.path).name.split("_")[0]
                if r.ds == "ds003478"
                else Path(r.path).parent.name + "/" + Path(r.path).stem
            )
        )
        g, j = (np.nan, "")
        if r.ds == "MODMA":
            g, j = (m.age[int(s)], str(m.gender[int(s)]).upper()[:1])
        if r.ds == "ds003478":
            g, j = (t.age[s], {"1": "F", "2": "M"}.get(str(t.sex[s]), str(t.sex[s]).upper()[:1]))
        for k in ("main", "other_eye") if r.ds == "ds003478" else ("main",):
            a("dep", r.ds, s, int(r.y), k, g, j, r.path)
    for r in schizophrenia_racz_aseeg().itertuples():
        a("sz", r.ds, r.sub, int(r.y), "main", r.age, r.sex.upper(), r.path)
        q = r.path.replace("_ec_raw_mat", "_eo_raw_mat")
        if r.ds == "ASEEG" and os.path.exists(q):
            a("sz", r.ds, r.sub, int(r.y), "other_eye", r.age, r.sex.upper(), q)
    for q in ("norm", "sch"):
        for p in sorted(glob.glob(str(R / f"MSU_SZ/{q}/**/*.eea"), recursive=True)):
            a("sz", "MSU", q + "_" + Path(p).stem, int(q == "sch"), "main", np.nan, "", p)
    t = pd.read_csv(R / "ADFTD/participants.tsv", sep="\t")
    for s, j, g, k in zip(t.participant_id, t.Gender, t.Age, t.Group):
        if k in "AC":
            a("ad", "ds004504", s, int(k == "A"), "main", g, j, str(R / f"ADFTD/{s}/eeg/{s}_task-eyesclosed_eeg.set"))
    for y, d in ((1, "1_AD"), (0, "5_HC")):
        for p in sorted(glob.glob(str(R / f"BrainLat/{d}/*/*/eeg/*.set"))):
            a("ad", "BrainLat", Path(p).parts[-3] + "_" + Path(p).parts[-4], y, "main", np.nan, "", p)
    n = {b for b in zipfile.ZipFile(R / "ADFSU/EEG_data.zip").namelist()}
    for g, y in (("AD", 1), ("Healthy", 0)):
        for k, c in (("main", "Eyes_closed"), ("other_eye", "Eyes_open")):
            for o in sorted({b.split("/")[3] for b in n if b.startswith(f"EEG_data/{g}/{c}/") and b.count("/") >= 4}):
                a("ad", "ADFSU", f"{g}_{o}", y, k, np.nan, "", f"EEG_data/{g}/{c}/{o}")
    for p in sorted(glob.glob(str(R / "APAVA/mat/**/*.mat"), recursive=True)):
        s = int(re.search("(\\d+)\\.mat", p).group(1))
        a("ad", "APAVA", f"{s:02d}", int(s in (1, 3, 6, 8, 9, 11, 12, 13, 15, 17, 19, 21)), "main", np.nan, "", p)
    return pd.DataFrame(L, columns="task ds sub y condition age sex path".split())
