# How the features and the evaluation developed

| Stage | Question | Outcome | Next decision |
|---|---|---|---|
| 1. Data release (March 23, 2026) | What does a run-to-failure history look like? | Four bearings, 89 to 137 one-minute snapshots each, speed changing hourly, heavy noise | Turn each snapshot into features |
| 2. Feature extraction | Which features survive speed changes? | Time, spectrum, envelope, wavelet and cross-channel features, plus fault bands recomputed from measured rpm | Make bearings comparable |
| 3. Normalisation | How to compare bearings with different baselines? | Ratios to each bearing's own first files, temperature and torque as fractions of the stop conditions, health index SI | Add trends |
| 4. Trends (final v2 extractor) | Does the rate of change matter? | 3- and 6-file slopes and rolling means for key features; 466 x 504 table | Model RUL |
| 5. Team pipelines (May to June 8) | How to predict from four histories? | Five parallel variants; final design mixes an ensemble, health-index trajectory anchors and stage bounds | Submit |
| 6. Leave-one-bearing-out check (December 2026) | What do the features alone achieve? | Forest 0.416 against a time-only prior 0.551; vibration helps only on the short-lived bearing | Treat average life as the baseline to beat |

## 1. Snapshots, not waveforms

Each training bearing comes as a folder of TDMS files: four vibration channels at 25.6 kHz for one minute, recorded every ten minutes until a stop condition.
With four histories in total, there is no way to train a model on raw waveforms, so every file becomes one row of features.

## 2. Features that follow the speed

The defect frequencies of a bearing (inner race BPFI, outer race BPFO, ball spin BSF, cage) scale with shaft speed.
The challenge gives them at 1,000 rpm, but the rig ran between about 700 and 990 rpm and changed every hour.
The extractor reads each file's mean rpm from the operation log and moves the bands accordingly, then measures energy, peak amplitude and energy ratio around the first harmonics.
Envelope analysis after band-pass filtering targets the impacts a damaged surface produces; wavelet energy ratios and cross-channel correlations describe how energy is distributed.

## 3. Comparing bearings

Absolute vibration levels differ between bearings because of mounting and sensors, so each bearing's vibration is divided by the average of its own first files, its healthy state.
Temperature is divided by 200 and torque by 20, the values at which the test stops, so both read as distance to the end of the test.
A simple health index combines them: `SI = V_norm + 0.1 x T_norm + 0.1 x Tor_norm`.
An earlier version also divided RMS by a fixed constant; the final extractor dropped that, since the per-bearing baseline already handles scale.

## 4. Team pipelines

The five team members each developed a full pipeline variant on the shared features and compared them by leave-one-bearing-out validation at several observation ratios, the same scheme as the official validation set.
The submitted design combined a regression ensemble on log RUL with a composite health index compared against the training trajectories, merged by weighted quantiles and bounded by degradation stage.
My variant set the over-prediction half-life in the internal scoring to the official 30 % (an earlier version used a different value) and estimated the shaft speed from each file's spectrum, so vibration could be compared within speed groups.

## 5. Asking what the features alone can do

For this write-up I went back to the committed feature table and compared a random forest on all features with a prior that uses no vibration at all: the average training life minus the time already elapsed.
The prior won on average (0.551 against 0.416).
It fails only on Train3, the bearing that died early, which is exactly where vibration helped.
That explains, after the fact, why the team's pipeline kept life-based anchors and used vibration mostly to decide how far a bearing deviates from the usual path.
