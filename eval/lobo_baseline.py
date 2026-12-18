"""Leave-one-bearing-out check of the extracted features.

There are only four run-to-failure bearings (Train1 to Train4), so every
honest estimate has to hold one whole bearing out: a random row split would
put neighbouring 10-minute snapshots of the same bearing on both sides.

For each held-out bearing the script predicts its remaining useful life at
the snapshots where 30, 40, 50, 65 and 80 % of its life has passed, and
scores each prediction with the challenge score (the same function as the
team's pipeline): 1 for a perfect guess, halved for every 30 % of
over-prediction or 50 % of under-prediction. Over-prediction is punished
harder because it means running a bearing past failure.

Three predictors:

* life prior: assume the bearing lives as long as the average training
  bearing, minus the time already elapsed (uses time, no vibration);
* random forest on the vibration, temperature and torque features
  (log RUL target, time and file index columns removed);
* both: the forest's estimate averaged with the life prior.

    pip install pandas numpy scikit-learn
    python eval/lobo_baseline.py
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

ROOT = Path(__file__).resolve().parents[1]
OVER_HL, UNDER_HL = 0.30, 0.50
RATIOS = (0.30, 0.40, 0.50, 0.65, 0.80)
LEAKY = ["train_id", "file_index", "file_name", "time_start_sec", "time_end_sec",
         "failure_time_sec_tdms", "RUL_sec", "op_time_sec"]


def score(actual, pred):
    actual = max(float(actual), 1.0)
    rel = (pred - actual) / actual
    hl = OVER_HL if rel >= 0 else UNDER_HL
    return float(np.clip(math.exp(-math.log(2) * abs(rel) / hl), 0, 1))


def main() -> None:
    df = pd.read_csv(ROOT / "feature" / "ALL_train_features_final.csv").copy()
    df["elapsed"] = df["time_end_sec"] - df.groupby("train_id")["time_end_sec"].transform("min")
    feats = [c for c in df.columns if c not in LEAKY + ["elapsed"] and pd.api.types.is_numeric_dtype(df[c])]
    results = {"life prior": [], "random forest": [], "both": []}
    lines = ["Leave-one-bearing-out, challenge score (1 = perfect)", f"features used: {len(feats)}", ""]
    lines.append(f"{'held out':<10}{'life':>8}" + "".join(f"{k:>16}" for k in results))
    for held in sorted(df.train_id.unique()):
        tr, te = df[df.train_id != held], df[df.train_id == held].sort_values("elapsed")
        mean_life = tr.groupby("train_id")["RUL_sec"].max().mean()
        rf = RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=0, n_jobs=-1)
        rf.fit(tr[feats].fillna(0), np.log1p(tr["RUL_sec"]))
        life = te["RUL_sec"].max()
        per = {k: [] for k in results}
        for r in RATIOS:
            row = te.iloc[(te["elapsed"] - r * life).abs().argmin()]
            actual = row["RUL_sec"]
            prior = max(mean_life - row["elapsed"], 600.0)
            forest = float(np.expm1(rf.predict(row[feats].fillna(0).to_frame().T)[0]))
            for k, p in (("life prior", prior), ("random forest", forest), ("both", (prior + forest) / 2)):
                per[k].append(score(actual, p))
        for k in results:
            results[k] += per[k]
        lines.append(f"{held:<10}{life / 3600:>7.1f}h" + "".join(f"{np.mean(per[k]):>16.3f}" for k in results))
    lines.append(f"{'mean':<18}" + "".join(f"{np.mean(v):>16.3f}" for v in results.values()))
    text = "\n".join(lines)
    print(text)
    (ROOT / "eval" / "lobo_baseline_result.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
