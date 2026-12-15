import argparse
import json
import os
import warnings
import zipfile
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import KFold
from src.features import get_feature_columns, prepare_features

warnings.filterwarnings("ignore")


def load_raw_dataset(data_path: str) -> pd.DataFrame:
    if data_path.endswith(".zip"):
        with zipfile.ZipFile(data_path, "r") as zf:
            csv_names = [n for n in zf.namelist() if n.endswith(".csv") and "Documentation" not in n]
            with zf.open(csv_names[0]) as f:
                return pd.read_csv(f, low_memory=False)
    return pd.read_csv(data_path, low_memory=False)


def load_weather(weather_path: str | None) -> pd.DataFrame | None:
    if weather_path and os.path.exists(weather_path):
        if weather_path.endswith(".parquet"):
            return pd.read_parquet(weather_path)
        return pd.read_csv(weather_path, low_memory=False)
    return None


def find_best_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    best_t = 0.50
    best_acc = -1.0
    for t in np.linspace(0.42, 0.58, 33):
        acc = accuracy_score(y_true, (probs >= t).astype(int))
        if acc > best_acc:
            best_acc = acc
            best_t = float(t)
    return round(best_t, 4)


def train_pipeline(data_path: str, model_dir: str, report_dir: str, weather_path: str | None = None, threshold: float = 25.0):
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(report_dir, exist_ok=True)

    raw_df = load_raw_dataset(data_path)
    weather_df = load_weather(weather_path)
    feat_df = prepare_features(raw_df, weather_df=weather_df)
    feature_cols = get_feature_columns(feat_df)

    X = feat_df[feature_cols].fillna(0).copy()
    y_reg = pd.to_numeric(feat_df["TAXI_OUT"], errors="coerce").to_numpy()
    y_cls = (y_reg >= threshold).astype(int)

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    oof_et_reg = np.zeros(len(X))
    oof_hgb_reg = np.zeros(len(X))
    oof_et_prob = np.zeros(len(X))
    oof_hgb_prob = np.zeros(len(X))

    for tr_i, val_i in kf.split(X):
        X_tr, X_va = X.iloc[tr_i].copy(), X.iloc[val_i].copy()
        y_tr_r, y_tr_c = y_reg[tr_i], y_cls[tr_i]

        g_mean = float(np.mean(y_tr_r))
        orig_map = pd.Series(y_tr_r).groupby(X_tr["ORIGIN_AIRPORT_ID"].to_numpy()).mean()
        dest_map = pd.Series(y_tr_r).groupby(X_tr["DEST_AIRPORT_ID"].to_numpy()).mean()
        oh_map = pd.Series(y_tr_r).groupby(X_tr["origin_hour_code"].to_numpy()).mean()

        for frame in (X_tr, X_va):
            frame["origin_oof_mean"] = frame["ORIGIN_AIRPORT_ID"].map(orig_map).fillna(g_mean)
            frame["dest_oof_mean"] = frame["DEST_AIRPORT_ID"].map(dest_map).fillna(g_mean)
            frame["origin_hour_oof_mean"] = frame["origin_hour_code"].map(oh_map).fillna(g_mean)

        reg_et = ExtraTreesRegressor(n_estimators=60, max_depth=18, min_samples_leaf=8, max_features=0.75, n_jobs=-1, random_state=42)
        reg_hgb = HistGradientBoostingRegressor(max_iter=240, learning_rate=0.06, max_leaf_nodes=80, min_samples_leaf=35, random_state=42)

        reg_et.fit(X_tr, y_tr_r)
        reg_hgb.fit(X_tr, y_tr_r)

        oof_et_reg[val_i] = np.clip(reg_et.predict(X_va), 1.0, 180.0)
        oof_hgb_reg[val_i] = np.clip(reg_hgb.predict(X_va), 1.0, 180.0)

        clf_et = ExtraTreesClassifier(n_estimators=60, max_depth=16, min_samples_leaf=8, max_features=0.75, n_jobs=-1, random_state=42)
        clf_hgb = HistGradientBoostingClassifier(max_iter=240, learning_rate=0.06, max_leaf_nodes=80, min_samples_leaf=35, random_state=42)

        clf_et.fit(X_tr, y_tr_c)
        clf_hgb.fit(X_tr, y_tr_c)

        oof_et_prob[val_i] = clf_et.predict_proba(X_va)[:, 1]
        oof_hgb_prob[val_i] = clf_hgb.predict_proba(X_va)[:, 1]

    oof_ens_reg = 0.45 * oof_et_reg + 0.55 * oof_hgb_reg
    oof_ens_prob = 0.45 * oof_et_prob + 0.55 * oof_hgb_prob
    best_prob_threshold = find_best_threshold(y_cls, oof_ens_prob)
    oof_ens_cls = (oof_ens_prob >= best_prob_threshold).astype(int)

    norm_mask = y_cls == 0
    cong_mask = y_cls == 1

    metrics = {
        "dataset_source": "BTS TranStats Full 37-Col (Jan 2026) + 15m/30m/60m Queue Proxies" + (" + ASOS Weather" if weather_df is not None else ""),
        "weather_integrated": bool(weather_df is not None),
        "total_raw_rows": int(len(raw_df)),
        "valid_rows": int(len(X)),
        "congested_threshold_min": float(threshold),
        "tuned_prob_threshold": best_prob_threshold,
        "mae": round(float(mean_absolute_error(y_reg, oof_ens_reg)), 3),
        "rmse": round(float(np.sqrt(mean_squared_error(y_reg, oof_ens_reg))), 3),
        "normal_mae": round(float(mean_absolute_error(y_reg[norm_mask], oof_ens_reg[norm_mask])), 3),
        "congested_mae": round(float(mean_absolute_error(y_reg[cong_mask], oof_ens_reg[cong_mask])), 3),
        "within_5m_pct": round(float(np.mean(np.abs(y_reg - oof_ens_reg) <= 5.0)) * 100, 2),
        "within_8m_pct": round(float(np.mean(np.abs(y_reg - oof_ens_reg) <= 8.0)) * 100, 2),
        "cls_accuracy_pct": round(float(accuracy_score(y_cls, oof_ens_cls)) * 100, 2),
        "cls_precision": round(float(precision_score(y_cls, oof_ens_cls, zero_division=0)), 4),
        "cls_recall": round(float(recall_score(y_cls, oof_ens_cls, zero_division=0)), 4),
        "cls_f1": round(float(f1_score(y_cls, oof_ens_cls, zero_division=0)), 4),
        "cls_roc_auc": round(float(roc_auc_score(y_cls, oof_ens_prob)), 4),
    }

    X_full = X.copy()
    global_mean = float(np.mean(y_reg))
    orig_full_map = pd.Series(y_reg).groupby(X_full["ORIGIN_AIRPORT_ID"].to_numpy()).mean().to_dict()
    dest_full_map = pd.Series(y_reg).groupby(X_full["DEST_AIRPORT_ID"].to_numpy()).mean().to_dict()
    oh_full_map = pd.Series(y_reg).groupby(X_full["origin_hour_code"].to_numpy()).mean().to_dict()

    X_full["origin_oof_mean"] = X_full["ORIGIN_AIRPORT_ID"].map(orig_full_map).fillna(global_mean)
    X_full["dest_oof_mean"] = X_full["DEST_AIRPORT_ID"].map(dest_full_map).fillna(global_mean)
    X_full["origin_hour_oof_mean"] = X_full["origin_hour_code"].map(oh_full_map).fillna(global_mean)

    final_et_reg = ExtraTreesRegressor(n_estimators=60, max_depth=18, min_samples_leaf=8, max_features=0.75, n_jobs=-1, random_state=42).fit(X_full, y_reg)
    final_hgb_reg = HistGradientBoostingRegressor(max_iter=240, learning_rate=0.06, max_leaf_nodes=80, min_samples_leaf=35, random_state=42).fit(X_full, y_reg)
    final_et_cls = ExtraTreesClassifier(n_estimators=60, max_depth=16, min_samples_leaf=8, max_features=0.75, n_jobs=-1, random_state=42).fit(X_full, y_cls)
    final_hgb_cls = HistGradientBoostingClassifier(max_iter=240, learning_rate=0.06, max_leaf_nodes=80, min_samples_leaf=35, random_state=42).fit(X_full, y_cls)

    artifact = {
        "feature_cols": list(X_full.columns),
        "global_mean": global_mean,
        "origin_map": orig_full_map,
        "dest_map": dest_full_map,
        "origin_hour_map": oh_full_map,
        "threshold": threshold,
        "prob_threshold": best_prob_threshold,
        "reg_models": {"et": final_et_reg, "hgb": final_hgb_reg},
        "cls_models": {"et": final_et_cls, "hgb": final_hgb_cls},
    }
    joblib.dump(artifact, os.path.join(model_dir, "taxi_out_ensemble_2026_final.joblib"))

    with open(os.path.join(report_dir, "metrics_summary.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/T_ONTIME_MARKETING_20261128_150151.zip")
    parser.add_argument("--weather", default="data/weather_jan2026_top30.csv")
    parser.add_argument("--model-dir", default="models")
    parser.add_argument("--report-dir", default="reports")
    parser.add_argument("--threshold", type=float, default=25.0)
    args = parser.parse_args()
    res = train_pipeline(args.data, args.model_dir, args.report_dir, args.weather, args.threshold)
    print(json.dumps(res, indent=2))
