from __future__ import annotations
import os, json, hashlib, yaml
import pandas as pd
import mlflow
import mlflow.sklearn
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from mlflow.tracking import MlflowClient
from .data_cleaning import FEATURES, model_frame

TRACKING_URI = "sqlite:///mlflow.db"
EXPERIMENT = "MP090-Cinema-Occupancy"
MODEL_NAME = "MP090-Cinema-Occupancy"

def make_pipeline(model):
    numeric = [c for c in FEATURES if c not in ("language", "location")]
    categorical = ["language", "location"]
    prep = ColumnTransformer([
        ("num", Pipeline([("imputer", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    return Pipeline([("prep", prep), ("model", model)])

def main():
    os.makedirs("models", exist_ok=True)
    raw = pd.read_csv("data/raw/train.csv")
    X, y = model_frame(raw, training=True)
    Xtr, Xval, ytr, yval = train_test_split(X, y, test_size=0.2, random_state=42)
    sha = hashlib.sha256(open("data/raw/train.csv", "rb").read()).hexdigest()
    mlflow.set_tracking_uri(TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT)
    candidates = [
      ("random_forest_300", RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=42, n_jobs=-1)),
      ("extra_trees_400", ExtraTreesRegressor(n_estimators=400, min_samples_leaf=2, random_state=42, n_jobs=-1)),
      ("random_forest_deeper", RandomForestRegressor(n_estimators=500, max_features=0.9, min_samples_leaf=1, random_state=17, n_jobs=-1)),
    ]
    best, best_mae, best_run = None, float("inf"), None
    for name, estimator in candidates:
        pipe = make_pipeline(estimator)
        with mlflow.start_run(run_name=name) as run:
            pipe.fit(Xtr, ytr)
            pred = pipe.predict(Xval)
            mae = mean_absolute_error(yval, pred)
            mlflow.log_params({"model": name, "data_sha256": sha, "random_state": 42})
            mlflow.log_metric("mae_validation", float(mae))
            mlflow.sklearn.log_model(pipe, artifact_path="model", serialization_format="cloudpickle")
            print(name, "MAE", round(mae, 4), "run_id", run.info.run_id)
            if mae < best_mae:
                best, best_mae, best_run = pipe, mae, run.info.run_id
    best.fit(X, y)
    import joblib
    joblib.dump(best, "models/v1_model.joblib")
    joblib.dump(best, "models/model.joblib")
    client = MlflowClient()
    try:
        client.create_registered_model(MODEL_NAME)
    except Exception:
        pass
    chosen = client.create_model_version(name=MODEL_NAME, source=f"runs:/{best_run}/model", run_id=best_run)
    client.set_registered_model_alias(MODEL_NAME, "champion", chosen.version)
    info={"experiment_name": EXPERIMENT, "best_run_id": best_run, "registered_model_name": MODEL_NAME,
          "champion_version": int(chosen.version), "validation_mae": float(best_mae), "data_sha256": sha}
    with open("reports/v1_info.json", "w") as f: json.dump(info, f, indent=2)
    findings_path="reports/findings.yaml"
    findings=yaml.safe_load(open(findings_path))
    findings["tracking"].update({"experiment_name": EXPERIMENT, "best_run_id": best_run,
        "registered_model_name": MODEL_NAME, "champion_version": int(chosen.version)})
    yaml.safe_dump(findings, open(findings_path,"w"), sort_keys=False)

if __name__ == "__main__": main()
