<div align="center">

# ⚙️ Bearing Remaining-Life Prediction

### Predicting when a bearing will fail, from vibration, with speed changing every hour and only four failures to learn from

<img src="https://img.shields.io/badge/Challenge-KSPHM----KIMM%202026-B91C1C?style=for-the-badge" alt="Challenge KSPHM--KIMM 2026"> <img src="https://img.shields.io/badge/Signal-25.6%20kHz%20vibration-0EA5E9?style=for-the-badge" alt="Signal 25.6 kHz vibration"> <img src="https://img.shields.io/badge/Features-504%20columns-16A34A?style=for-the-badge" alt="Features 504 columns"> <img src="https://img.shields.io/badge/scikit--learn-ensemble-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white" alt="scikit-learn ensemble">

[Journey](docs/JOURNEY.md)

</div>

| 🎯 Problem | 🛠️ What I built | 📈 Result |
|:--|:--|:--|
| An unexpected bearing failure stops a line; the rig changed speed every hour and gave only 4 run-to-failure histories | TDMS feature extraction: time, spectrum, fault bands at the measured rpm, envelope, wavelet and cross-channel features, one row per file | A **466 x 504** training table used by the team's final pipeline<br>Hold-one-bearing-out check: life prior **0.551** beats a feature forest **0.416** |

| | |
|---|---|
| Context | KSPHM-KIMM Machine Data Challenge 2026 (Korean Society for PHM and Korea Institute of Machinery and Materials), March to June 2026 |
| Team | 포크착기: 김영민, 이승훈, 정혜빈, 유정원, 이채원 (Hongik University, Industrial Data Engineering) |
| My role | TDMS feature extraction (`feature/extract_features.py`), the training feature table, and one of the team's five final pipeline variants |
| Stack | Python, NumPy, SciPy, PyWavelets, nptdms, scikit-learn |

## 📌 Overview

Predicting how long a degrading bearing will last from its vibration.
The challenge gave four bearings run to failure on a noisy test rig (Train1 to Train4) and asked for the remaining useful life (RUL) of separate validation bearings observed only partway.
This repository holds my part of team 포크착기's entry: the feature extraction that turns each raw TDMS vibration file into one row of 500 health features, the resulting training table, and a leave-one-bearing-out check of what those features can and cannot predict.

The check shows the central difficulty of the challenge in one line: a random forest on all 496 usable features scores **0.416** on the challenge metric, below a time-only prior that ignores vibration entirely (**0.551**).
That result is why the team's final pipeline did not trust a learned regressor on its own.

## 💡 Why this exists

> 🔩 *One bearing died after 15 hours, another lasted 23. For most of their lives the vibration looked much the same.*

Bearings fail by wear, fatigue and cracking, and a surprise failure stops a whole line. Predicting remaining life from vibration lets maintenance happen just before failure instead of on a fixed schedule.

The challenge made this hard on purpose: rotation speed changed every hour between about 700 and 990 rpm, the rig was noisy, only one minute in every ten was recorded, and there were **only four complete run-to-failure histories** to learn from.

**My part:** turn raw 25.6 kHz waveforms into features that mean the same thing at every speed, so the team's models have something physical to stand on.

## 🏗️ Architecture

```mermaid
%%{init: {"htmlLabels": false}}%%
flowchart LR
    T(["📼 TDMS file<br/>4 channels, 25.6 kHz, 1 min"]):::input --> TD["⏱️ Time domain<br/>RMS, kurtosis, crest"]:::rule
    T --> SP["🌈 Spectrum<br/>centroid, entropy, bands"]:::rule
    T --> FB["🎯 Fault bands at measured rpm<br/>BPFI, BPFO, BSF, cage"]:::rule
    T --> EW["〰️ Envelope and wavelet energy"]:::rule
    T --> XC["🔗 Cross-channel correlation"]:::rule
    OP[("🌡️ rpm, torque, temperature")]:::store --> ROW
    TD & SP & FB & EW & XC --> ROW["🧾 One row per file"]:::ai
    ROW --> NM["📏 Normalise to each bearing's<br/>own healthy start"]:::rule
    NM --> TB["📊 466 x 504 feature table"]:::out
    TB --> TEAM["🤝 Team ensemble<br/>life anchor plus health stage"]:::ai
    classDef input fill:#FFF3E0,stroke:#FB8C00,stroke-width:2px,color:#E65100
    classDef ai fill:#EDE7F6,stroke:#7E57C2,stroke-width:2px,color:#4527A0
    classDef rule fill:#E8F5E9,stroke:#43A047,stroke-width:2px,color:#1B5E20
    classDef store fill:#E3F2FD,stroke:#1E88E5,stroke-width:2px,color:#0D47A1
    classDef out fill:#FCE4EC,stroke:#D81B60,stroke-width:2px,color:#880E4F
    classDef warn fill:#FFEBEE,stroke:#E53935,stroke-width:2px,color:#B71C1C
    classDef hw fill:#ECEFF1,stroke:#546E7A,stroke-width:2px,color:#263238
```

The team's final pipeline (described in the team report) built on this table: an ensemble of ridge, Bayesian ridge, random forest, extra trees and gradient boosting on log RUL; a composite health index compared with the training bearings' trajectories to produce four reference estimates; and a weighted-quantile merge with bounds that depend on the detected degradation stage.

## 🧭 Design decisions

| Decision | Alternative we rejected | Why |
|---|---|---|
| One feature row per TDMS file (one-minute snapshot) | Model raw 25.6 kHz waveforms | Four bearings are far too few for a deep model on raw signals; hand-built features carry the physics |
| Fault-frequency band energies (BPFI, BPFO, BSF, cage) recomputed from each file's measured rpm | Fixed frequencies at 1,000 rpm | Speed changes every hour, so a fixed band drifts off the defect frequency |
| Normalise vibration against each bearing's own first files | Normalise across bearings | Sensor mounting and baseline level differ per bearing; degradation is relative to its own healthy state |
| Temperature divided by 200 and torque by 20 | Raw values | These are the test's stop conditions, so the ratio reads as distance to the end of the test |
| Envelope, wavelet, cross-channel and 3- and 6-file trend features | Snapshot statistics only | Remaining life depends on how fast health is changing, not only on its level |
| Leave-one-bearing-out validation | Random row split | Neighbouring snapshots of one bearing are near copies; a row split would leak |

## 🚀 Quick start

    pip install -r requirements.txt
    KSPHM_DATA=/path/to/challenge_data python feature/extract_features.py   # rebuilds the feature table from the TDMS files
    python eval/lobo_baseline.py                                            # runs on the committed table, no raw data needed

The raw TDMS files are distributed by the KIMM machine data platform to registered participants and are not included.

## 📊 Evaluation

> [!NOTE]
> With four bearings, "how long bearings usually last" scores **0.551** on a held-out bearing against **0.416** for a forest on vibration features. That is why the team kept a life-based anchor.

### The metric

Each prediction scores `exp(-ln 2 x |error| / half-life)`, where the error is relative to the true RUL and the half-life is 30 % for over-prediction and 50 % for under-prediction.
A perfect guess scores 1, and over-prediction is punished harder because it means running a bearing past failure.

### What the features can predict on an unseen bearing

`eval/lobo_baseline.py` holds out one whole bearing at a time, trains on the other three, and predicts the held-out bearing's RUL at the moments when 30, 40, 50, 65 and 80 % of its life has passed.

| Held-out bearing | Life | Time-only prior | Random forest on features | Average of both |
|---|---|---|---|---|
| Train1 | 20.8 h | 0.707 | 0.433 | 0.549 |
| Train2 | 18.8 h | 0.843 | 0.639 | 0.753 |
| Train3 | 14.7 h | 0.135 | **0.277** | 0.164 |
| Train4 | 22.7 h | 0.518 | 0.313 | 0.400 |
| **Mean** | | **0.551** | 0.416 | 0.466 |

The time-only prior assumes every bearing lives as long as the average training bearing.
It wins on the three bearings whose life is close to that average and fails badly on Train3, which died early.
The forest, using vibration, is the only method that helps on Train3, but with three training bearings it cannot learn a mapping that transfers, and it loses everywhere else.

So with four histories, "how long do bearings usually last" is a stronger signal than any single learned vibration model, and vibration is most valuable for spotting the bearing that deviates from the usual life.
That is the reasoning behind the team's final design: keep a life-based anchor, use the health index to detect which stage a bearing is in and whether it is deviating, and bound the learned estimate by stage instead of trusting it directly.

### Limitations

- Four bearings: every number above moves a lot if one bearing changes.
- The labels place failure at the last recorded file, but the organisers note that a bearing can fail between recordings, so the true failure can be up to ten minutes later.
- The team's final pipeline and its official validation score are not in this repository; this check covers the feature table only.

## 🔭 What came next

1. Use the time-only prior as an explicit baseline in every experiment, so a model is kept only if it beats "average life minus elapsed time".
2. Learn a health index that predicts deviation from the average life, which is where vibration helped (Train3), instead of predicting RUL directly.
3. Calibrate the prediction toward under-estimation, since the metric forgives under-prediction more.

## 🗂️ Repository layout

| Path | Contents |
|---|---|
| `feature/extract_features.py` | TDMS to feature-row extraction, baseline normalisation, health index, trends |
| `feature/ALL_train_features_final.csv` | The resulting training table (4 bearings, 466 files, 504 columns) |
| `eval/lobo_baseline.py` | Leave-one-bearing-out check with the challenge metric, and its result file |
| `docs/JOURNEY.md` | How the features and the evaluation developed |

## 🧠 What I learned

With very few run-to-failure histories, the honest baseline is not "no model" but "the average life", and it is surprisingly hard to beat.
Physics-informed features (fault frequencies at the measured speed) only become useful once the evaluation holds out whole bearings; a row split would have made any feature look good.
