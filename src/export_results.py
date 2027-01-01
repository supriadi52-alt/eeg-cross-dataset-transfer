"""Step 9. Writes the files in results/ from the output of the earlier steps (run in the work folder; argument: target folder)."""

import json, shutil, sys
from pathlib import Path
import pandas as pd

OUT = Path(sys.argv[1])
S = json.load(open("transfer_summary.json"))
rows = [k.split("|") + v for k, v in S["O"].items()]
pd.DataFrame(rows, columns="model task test_dataset setting balanced_accuracy balanced_accuracy_sd auroc auroc_sd".split())[
    "task test_dataset model setting balanced_accuracy balanced_accuracy_sd auroc auroc_sd".split()
].to_csv(OUT / "transfer_per_dataset.csv", index=False)
C = [k.split("|") + v for k, v in S["CI"].items()]
pd.DataFrame([c for c in C if c[2] != "difference"], columns="model task setting balanced_accuracy auroc ci_low ci_high auroc_ci_low auroc_ci_high".split()).to_csv(
    OUT / "transfer_disorder_means.csv", index=False)
pd.DataFrame([c for c in C if c[2] == "difference"], columns="model task setting matched_minus_within ci_low ci_high all_minus_matched ci_low_2 ci_high_2".split()).drop(
    columns="setting").to_csv(OUT / "transfer_differences.csv", index=False)
F = pd.read_csv("feature_effects.csv", low_memory=False).rename(columns=dict(k="n_datasets", g="g_average", lo="ci_low", hi="ci_high"))
F.round(4).to_csv(OUT / "feature_effects.csv", index=False)
for f in ("transfer_factors.csv", "sensitivity_average.csv", "feature_summary.json", "spectra_groups.csv", "leave_one_out.csv", "eye_state_same_persons.csv"):
    shutil.copy(f, OUT / f)
