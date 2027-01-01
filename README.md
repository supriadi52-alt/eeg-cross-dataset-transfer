# Cross-dataset transfer in EEG-based diagnosis of brain disorders

Code and results for the article

> Supriadi, Y. I. Kurniawan, A. A. Ajhari, M. Pratama, W. Jatmiko.
> *Cross-dataset transfer in EEG-based diagnosis of brain disorders: an empirical evaluation.*

The study asks whether EEG-based diagnosis of Parkinson's disease, depression, schizophrenia and Alzheimer's disease transfers to a
dataset that was not used for training, which EEG features recur across datasets, and whether age, sex, medication or eye state
account for them. It uses 18 dataset entries and six models: a support vector machine on EEG features, tangent-space logistic
regression, EEGNet, EEG Conformer, Medformer and LaBraM.

## Contents

```
src/        code, one script per step
results/    the results of the article, at the level of datasets and disorders
figures/    figures 1-6 of the article; figure 1 is editable in draw.io
```

No EEG data and no information on individual persons are included.

## Results files

Tasks: `pd` Parkinson, `dep` depression, `sz` schizophrenia, `ad` Alzheimer. Settings: `within` (five-fold cross-validation within a dataset),
`matched` (trained on the other datasets with the same number of persons), `transfer` (trained on all persons of the other datasets).

| File | Content | Article |
| --- | --- | --- |
| `transfer_per_dataset.csv` | Balanced accuracy (%) and AUROC (x100) of every model on every test dataset, mean and SD over seeds. Includes the age and sex baseline and one support vector machine per feature group | Tables 4 and 6, figures 3 and 6 |
| `transfer_disorder_means.csv` | Mean per disorder with 95% bootstrap intervals | Table 5, figure 2 |
| `transfer_differences.csv` | Matched minus within (`ci_low`, `ci_high`) and all persons minus matched (`ci_low_2`, `ci_high_2`), percentage points | Table 5 and text |
| `feature_effects.csv` | Every feature in every dataset: Hedges' g (patients minus controls), random-effects average, I2, p and q values, significance with fixed effects (`sig_fixed`), and the effects after age and sex, in the other eye state and OFF medication | Figure 3, RQ2 and RQ3 |
| `feature_summary.json` | Effects of the summary features averaged over channels, effects per 1 Hz bin, counts of significant features | Figures 4 and 5 |
| `transfer_factors.csv` | Performance within the dataset, agreement of effects, and share classified as patients, per test dataset | Figure 6 |
| `sensitivity_average.csv` | Number of significant features with random effects, fixed effects and the two forms of the Hartung-Knapp interval | Text |
| `leave_one_out.csv` | Number of significant features when one dataset is left out | Text |
| `eye_state_same_persons.csv` | Effects of the significant features in the two eye states of the same persons | Text |
| `spectra_groups.csv` | Mean relative spectrum of patients and controls in each dataset | Figure S1 |

In `feature_effects.csv`, `persists_*` is the outcome of each test and applies to features with `sig = True`. Absolute features
(`abs`, `offset`, `activity`) are not given for BrainLat, because the amplitude of its groups differs.

## Data

Obtain the datasets from their providers and place each in its own folder under one root.

| Folder | Dataset | Source |
| --- | --- | --- |
| `ds002778`, `ds003490`, `ds004584`, `ds007526`, `ds003478` | Parkinson (four) and depression | OpenNeuro, versions 1.0.5, 1.1.0, 1.0.0, 1.0.2, 1.1.0 |
| `ADFTD` | ds004504 | OpenNeuro, version 1.0.9 |
| `TURKU_PD` | Turku | osf.io/pehj9 |
| `TDBRAIN_Dataset_V3_2` | TDBRAIN, release 3.2 | Synapse syn25671079, on request |
| `BrainLat` | BrainLat (folders `1_AD`, `5_HC`) | Synapse, on request |
| `HUSM` | HUSM | figshare, doi:10.6084/m9.figshare.4244171 |
| `MODMA` | MODMA, 128 channels at rest | modma.lzu.edu.cn, on request |
| `EDRA` | EDRA | github.com/EllieYLJ/EEG-GA-LASSO |
| `ASEEG` | ASEEG | Zenodo 18029536 |
| `Schizophrenia Racz` | Racz | Zenodo 14808295 |
| `MSU_SZ` | MSU | brain.bio.msu.ru/eeg_schizophrenia.htm |
| `ADFSU` | ADFSU (`EEG_data.zip`) | osf.io/2v5md |
| `APAVA` | APAVA | osf.io/jbysn |

Notes on the data: recordings with incomplete or unreadable files were not used (14 controls in BrainLat, three patients in EDRA). HUSM and
Racz each contain two pairs of identical recordings under different participant numbers, and ADFSU one recording under five numbers; they were
kept as released. ADFSU and EDRA are described as filtered up to 30 and 40 Hz before release.

## Running

```bash
pip install -r requirements.txt
export EEG_DATA=/path/to/raw/datasets
export LABRAM_DIR=/path/to/LaBraM      # clone of github.com/935963004/LaBraM, including checkpoints/labram-base.pth
mkdir work && cd work                  # every script reads from and writes to the current folder

python ../src/preprocess.py            # 1  250 Hz, notch, 1-45 Hz, average reference, ICA with ICLabel, 4 s windows
python ../src/prepare.py               # 2  one array per disorder, persons.csv
python ../src/features.py pd dep sz ad # 3  EEG features (GPU)
python ../src/feature_effects.py       # 4  effects per dataset, averages, tests of non-disease factors
python ../src/classical.py             # 5a support vector machine, tangent space, age and sex
python ../src/classical_matched.py     # 5b the same with matched size
python ../src/queue_deep.py            # 6  deep models, two GPUs
python ../src/queue_deep.py matched    #    the same with matched size
python ../src/summarise_transfer.py    # 7  balanced accuracy, AUROC, intervals
python ../src/summarise_features.py    # 8  summary features and counts
python ../src/sensitivity.py           #    other ways of averaging
python ../src/robustness.py            #    one dataset left out, eye states of the same persons
python ../src/spectra.py               #    mean spectra of patients and controls
python ../src/export_results.py ../results  # 9
python ../src/figures.py               #    figures 2 to 6 and S1, from the files in results/
```

All steps can be interrupted and repeated; finished recordings and runs are skipped. The number of parallel processes is set with `NJ`.
Steps 1 to 5, 7 and 8 are deterministic. The deep models depend on the GPU and can differ slightly between machines.

`persons.csv` and `recordings.csv` hold data on individual persons and must not be shared.

## Terms of the datasets

The code is under the MIT licence. The datasets remain under the terms of their providers. The EDF headers of HUSM contain personal
information; the code reads only the signals and the channel names, and these headers should not be copied or exported.

## Use of AI tools

The code was written with the assistance of Claude (Anthropic).
