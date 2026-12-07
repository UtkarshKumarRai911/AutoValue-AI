"""Grouped evaluation, baseline comparison and calibrated uncertainty."""
import argparse
import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from autovalue.data import CAT, NUM, FEATURES, TARGET

SEED = 42

def split(df):
    traincal, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=SEED).split(df, groups=df.group_id))
    remaining = df.iloc[traincal]
    train, cal = next(GroupShuffleSplit(n_splits=1, test_size=.25, random_state=SEED+1).split(remaining, groups=remaining.group_id))
    return remaining.iloc[train], remaining.iloc[cal], df.iloc[test]

def prepare(df):
    x = df[FEATURES].copy()
    for c in CAT:
        x[c] = x[c].astype(object).where(x[c].notna(), np.nan)
    return x

def pipeline(model):
    pre = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUM),
        ("categorical", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="unknown")),
                                  ("encode", OneHotEncoder(handle_unknown="ignore", min_frequency=3))]), CAT),
    ])
    return Pipeline([("preprocess", pre), ("model", model)])

def metrics(y, p):
    return {"mae_inr": float(mean_absolute_error(y, p)),
            "rmse_inr": float(np.sqrt(mean_squared_error(y, p))),
            "r2": float(r2_score(y, p))}

def conformal_radius(y, pred, alpha=.1):
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between zero and one")
    residual = np.sort(np.abs(np.asarray(y)-np.asarray(pred)))
    k = math.ceil((len(residual)+1)*(1-alpha))
    if not 1 <= k <= len(residual):
        raise ValueError("Calibration set too small for requested coverage")
    return float(residual[k-1])

def run(df, output):
    train, cal, test = split(df)
    x, y = prepare(train), train[TARGET]
    cv = GroupKFold(n_splits=5)
    candidates = {"median": DummyRegressor(strategy="median"),
                  "ridge": Ridge(alpha=10),
                  "random_forest": RandomForestRegressor(n_estimators=180, min_samples_leaf=2, random_state=SEED, n_jobs=2)}
    scores = {}
    for name, model in candidates.items():
        scores[name] = float(-cross_val_score(pipeline(model), x, y, cv=cv, groups=train.group_id,
                                              scoring="neg_mean_absolute_error", error_score="raise").mean())
    winner = min(scores, key=scores.get)
    fitted = pipeline(candidates[winner]).fit(x, y)
    radius = conformal_radius(cal[TARGET], fitted.predict(prepare(cal)))
    pred = fitted.predict(prepare(test))
    lower, upper = np.maximum(0, pred-radius), pred+radius
    report = {"selected_model": winner, "cv_mae_inr": scores,
              "partition_rows": {"train":len(train), "calibration":len(cal), "test":len(test)},
              "test": metrics(test[TARGET], pred),
              "interval": {"nominal_coverage":.9, "radius_inr":radius,
                           "test_coverage":float(np.mean((test[TARGET]>=lower)&(test[TARGET]<=upper))),
                           "mean_width_inr":float(np.mean(upper-lower))}}
    errors = test[["brand", TARGET]].copy()
    errors["prediction_inr"] = pred
    errors["absolute_error_inr"] = np.abs(errors[TARGET]-pred)
    segment = errors.groupby("brand").absolute_error_inr.agg(["count","mean"]).query("count >= 10")
    output.mkdir(parents=True, exist_ok=True)
    errors.to_csv(output/"test_predictions.csv", index=False)
    segment.rename(columns={"mean":"mae_inr"}).to_csv(output/"brand_errors.csv")
    (output/"metrics.json").write_text(json.dumps(report, indent=2))
    joblib.dump({"pipeline":fitted, "radius":radius, "features":FEATURES}, output/"model.joblib")
    print(json.dumps(report, indent=2))
    return report

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", type=Path, default=Path("data/processed/cars.csv"))
    p.add_argument("--output", type=Path, default=Path("artifacts"))
    a = p.parse_args()
    run(pd.read_csv(a.data, dtype={"group_id":str}), a.output)

if __name__ == "__main__":
    main()
