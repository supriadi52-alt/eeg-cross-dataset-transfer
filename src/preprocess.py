"""Step 1. Preprocessing of all recordings -> clean/<recording>.npz and recordings.csv.

250 Hz, notch at the line frequency, 1-45 Hz, common average, extended infomax ICA with ICLabel (artefact probability >= 0.9 removed),
non-overlapping 4 s windows. ADFSU and APAVA are short segments and are processed without ICA."""

import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"
os.environ["MNE_LOGGING_LEVEL"] = "ERROR"
os.environ["PYTHONWARNINGS"] = "ignore"
import sys, time, warnings, zipfile, mne, numpy as np, pandas as pd, scipy.io as sio
from pathlib import Path
from joblib import Parallel, delayed
from scipy.signal import iirnotch, filtfilt
from mne_icalabel.iclabel import iclabel_label_components
from cohorts import *

warnings.filterwarnings("ignore")
OUT = Path("clean")
OUT.mkdir(exist_ok=True)


def process_short(x, fs, ln, ch, n1):
    """Short segments: no ICA."""
    b, a = iirnotch(ln, 30, fs)
    raw = mne.io.RawArray(filtfilt(b, a, np.nan_to_num(x)) * 1e-06, mne.create_info(ch, fs, "eeg"))
    raw.resample(250)
    raw.filter(1.0, 45.0)
    raw.set_eeg_reference("average", projection=False)
    x = raw.get_data() * 1000000.0
    s0 = (x.shape[1] - n1 * 1000) // 2
    return [x[:, s0 + k * 1000 : s0 + (k + 1) * 1000] for k in range(n1)]


def process_one(i, r):
    f = OUT / f"{i:04d}.npz"
    if f.exists():
        return None
    try:
        t0 = time.time()
        if r.ds == "APAVA":
            d = sio.loadmat(r.path, squeeze_me=True, struct_as_record=False)["data"]
            lab = list(d.label)
            o = [lab.index(OLD_NAMES.get(c, c)) for c in AP]
            X = [
                w
                for t in (d.trial if d.trial.dtype == object else d.trial if d.trial.ndim == 3 else [d.trial])
                for w in process_short(t[o].astype(float), 256.0, 50, AP, 1)
            ]
            np.savez(f, X=np.stack(X).astype("f4"), ch=AP, removed=0, n_components=0, seconds=time.time() - t0)
            return None
        if r.ds == "ADFSU":
            z = zipfile.ZipFile(R / "ADFSU/EEG_data.zip")
            n = set(z.namelist())
            q = lambda c: next(
                (a for a in (f"{r.path}/{v}.txt" for v in (c, c.upper(), OLD_NAMES.get(c, c))) if a in n)
            )
            x = np.stack([np.array(z.read(q(c)).split(), float)[:1024] for c in C])
            np.savez(
                f,
                X=np.stack(process_short(x, 128.0, 60, C, 2)).astype("f4"),
                ch=C,
                removed=0,
                n_components=0,
                seconds=time.time() - t0,
            )
            return None
        x, fs, sp, ch, ln = read_recording(r.ds, r)
        raw = mne.io.RawArray(np.nan_to_num(x) * 1e-06, mne.create_info(ch, fs, "eeg"))
        raw.set_montage(M)
        if fs != 250:
            raw.resample(250)
        raw.notch_filter([ln])
        raw.filter(1.0, 45.0)
        raw.set_eeg_reference("average", projection=False)
        n = len(ch) - 1
        ica = mne.preprocessing.ICA(
            n_components=n, method="infomax", fit_params=dict(extended=True), random_state=0, max_iter="auto"
        ).fit(raw)
        pr = iclabel_label_components(raw, ica)
        ex = np.where(pr[:, 1:6].max(1) >= 0.9)[0]
        q = ica.apply(raw.copy(), exclude=[int(a) for a in ex]) if len(ex) else raw
        q.set_eeg_reference("average", projection=False)
        x = q.get_data() * 1000000.0
        sp = [(2, x.shape[1] / 250)] if sp is None else sp
        st = [s for u, v in sp for s in range(int(u * 250), int(min(v * 250, x.shape[1])) - 1000 + 1, 1000)]
        np.savez(
            f,
            X=np.stack([x[:, s : s + 1000] for s in st]).astype("f4"),
            ch=ch,
            removed=len(ex),
            n_components=n,
            seconds=time.time() - t0,
        )
        return None
    except Exception as e:
        return f"{i} {r.ds} {r.sub} {r.condition} {type(e).__name__}: {str(e)[:160]}"


if __name__ == "__main__":
    if not os.path.exists("recordings.csv"):
        L = list_recordings()
        L.to_csv("recordings.csv", index=False)
    L = pd.read_csv("recordings.csv", dtype={"sub": str}, keep_default_na=True)
    L["sex"] = L.sex.fillna("")
    print(L.groupby(["task", "ds", "condition", "y"]).size().unstack().to_string(), flush=True)
    print(
        L.groupby(["task", "ds", "y"])
        .agg(
            age=("age", "mean"),
            n_age=("age", "count"),
            P=("sex", lambda s: (s == "F").sum()),
            L=("sex", lambda s: (s == "M").sum()),
        )
        .round(1)
        .to_string(),
        flush=True,
    )
    if len(sys.argv) > 1:
        L = L.groupby(["ds", "condition"]).head(1)
    for m in Parallel(int(os.environ.get("NJ", 36)), return_as="generator_unordered")(
        (delayed(process_one)(r.Index, r) for r in L.itertuples())
    ):
        if m:
            print("FAILED", m, flush=True)
    print("DONE", len(list(OUT.glob("*.npz"))), "of", len(L), flush=True)
