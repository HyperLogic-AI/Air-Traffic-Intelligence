import argparse
import json
import os
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, roc_auc_score
from src.features import prepare_features
from train import load_raw_dataset, load_weather


def evaluate_model(data_path: str, model_path: str, report_dir: str, weather_path: str | None = None):
    os.makedirs(report_dir, exist_ok=True)
    artifact = joblib.load(model_path)

    raw_df = load_raw_dataset(data_path)
    weather_df = load_weather(weather_path)
    feat_df = prepare_features(raw_df, weather_df=weather_df)
    X = feat_df.copy()
    g_mean = artifact["global_mean"]
    X["origin_oof_mean"] = X["ORIGIN_AIRPORT_ID"].map(artifact["origin_map"]).fillna(g_mean)
    X["dest_oof_mean"] = X["DEST_AIRPORT_ID"].map(artifact["dest_map"]).fillna(g_mean)
    if "origin_hour_map" in artifact:
        X["origin_hour_oof_mean"] = X["origin_hour_code"].map(artifact["origin_hour_map"]).fillna(g_mean)
    for col in artifact["feature_cols"]:
        if col not in X.columns:
            X[col] = 0
    X = X[artifact["feature_cols"]].fillna(0)

    y_reg = pd.to_numeric(feat_df["TAXI_OUT"], errors="coerce").to_numpy()
    y_cls = (y_reg >= artifact["threshold"]).astype(int)

    reg_m = artifact["reg_models"]
    cls_m = artifact["cls_models"]

    pred_reg = (
        0.45 * np.clip(reg_m["et"].predict(X), 1.0, 180.0)
        + 0.55 * np.clip(reg_m["hgb"].predict(X), 1.0, 180.0)
    )
    pred_prob = 0.45 * cls_m["et"].predict_proba(X)[:, 1] + 0.55 * cls_m["hgb"].predict_proba(X)[:, 1]
    prob_th = artifact.get("prob_threshold", 0.5)
    pred_cls = (pred_prob >= prob_th).astype(int)

    eval_report = {
        "samples": int(len(X)),
        "prob_threshold": prob_th,
        "mae_min": round(float(mean_absolute_error(y_reg, pred_reg)), 3),
        "rmse_min": round(float(np.sqrt(mean_squared_error(y_reg, pred_reg))), 3),
        "within_5m_pct": round(float(np.mean(np.abs(y_reg - pred_reg) <= 5.0)) * 100, 2),
        "within_8m_pct": round(float(np.mean(np.abs(y_reg - pred_reg) <= 8.0)) * 100, 2),
        "cls_accuracy_pct": round(float(accuracy_score(y_cls, pred_cls)) * 100, 2),
        "cls_roc_auc": round(float(roc_auc_score(y_cls, pred_prob)), 4),
    }

    out_path = os.path.join(report_dir, "test_evaluation.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(eval_report, f, indent=2)

    print(json.dumps(eval_report, indent=2))
    return eval_report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/T_ONTIME_MARKETING_20261128_150151.zip")
    parser.add_argument("--weather", default="data/weather_jan2026_top30.csv")
    parser.add_argument("--model", default="models/taxi_out_ensemble_2026_final.joblib")
    parser.add_argument("--report-dir", default="reports")
    args = parser.parse_args()
    evaluate_model(args.data, args.model, args.report_dir, args.weather)
