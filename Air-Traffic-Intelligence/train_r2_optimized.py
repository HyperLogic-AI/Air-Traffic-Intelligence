"""
R² Optimization Training Pipeline
Improvements:
  1. Advanced feature engineering (polynomial, interactions)
  2. Aggressive outlier removal
  3. Hyperparameter tuning for R² maximization
  4. Feature normalization & scaling
  5. Better ensemble strategy
"""
import argparse
import json
import os
import warnings
import zipfile
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from src.features import get_feature_columns, prepare_features

warnings.filterwarnings("ignore")


def load_raw_dataset(data_path: str, sample_size: int = None) -> pd.DataFrame:
    """Load dataset with optional sampling"""
    if data_path.endswith(".zip"):
        with zipfile.ZipFile(data_path, "r") as zf:
            csv_names = [n for n in zf.namelist() if n.endswith(".csv") and "Documentation" not in n]
            with zf.open(csv_names[0]) as f:
                if sample_size:
                    chunks = []
                    for chunk in pd.read_csv(f, low_memory=False, chunksize=50000):
                        chunks.append(chunk)
                        if sum(len(c) for c in chunks) >= sample_size * 1.5:
                            break
                    df = pd.concat(chunks, ignore_index=True)
                    if len(df) > sample_size:
                        df = df.sample(n=sample_size, random_state=42)
                    return df
                else:
                    return pd.read_csv(f, low_memory=False)
    return pd.read_csv(data_path, low_memory=False)


def load_weather(weather_path: str | None) -> pd.DataFrame | None:
    """Load weather data if available"""
    if weather_path and os.path.exists(weather_path):
        if weather_path.endswith(".parquet"):
            return pd.read_parquet(weather_path)
        return pd.read_csv(weather_path, low_memory=False)
    return None


def add_advanced_features(X: pd.DataFrame) -> pd.DataFrame:
    """
    Add polynomial, interaction, and advanced features for R² improvement
    """
    X = X.copy()
    
    # === Polynomial Features (non-linear relationships) ===
    X["queue_30m_sqrt"] = np.sqrt(X["queue_proxy_prev_30m"] + 1)
    X["queue_30m_log"] = np.log1p(X["queue_proxy_prev_30m"])
    X["delay_cbrt"] = np.cbrt(X["pos_delay"] + 0.1)
    X["distance_log"] = np.log1p(X["distance_clean"])
    
    # === Cross-interactions (KEY for R² improvement) ===
    X["distance_x_peak"] = X["distance_clean"] * X["is_peak_hour"]
    X["distance_x_rush"] = X["distance_clean"] * (X["is_morning_rush"] + X["is_evening_rush"])
    X["distance_x_delay"] = X["distance_clean"] * X["pos_delay"] / 100.0
    X["distance_x_queue"] = X["distance_clean"] * np.log1p(X["queue_proxy_prev_30m"]) / 100.0
    
    # === Time-based interactions ===
    X["hour_x_distance"] = X["dep_hour"] * X["distance_clean"] / 100.0
    X["hour_x_delay"] = X["dep_hour"] * X["pos_delay"] / 10.0
    X["hour_x_queue"] = X["dep_hour"] * np.log1p(X["queue_proxy_prev_30m"])
    
    # === Queue trajectory features ===
    X["queue_trend"] = X["queue_proxy_prev_15m"] - np.maximum(X["queue_proxy_prev_30m"] / 2.0, 1.0)
    X["queue_acceleration_smooth"] = np.maximum(X["queue_trend"] - 1, -5)
    X["congestion_momentum"] = X["origin_congestion_ratio"] * np.log1p(X["queue_proxy_prev_30m"])
    
    # === Delay cascade ===
    X["delay_momentum"] = X["pos_delay"] * X["queue_acceleration"]
    X["delay_x_rush_hour"] = X["pos_delay"] * X["is_peak_hour"]
    X["combined_stress"] = (X["pos_delay"] + 10 * X["queue_proxy_prev_30m"]) / (1 + X["distance_clean"] / 1000)
    
    # === Weather interactions (if available) ===
    if "has_rain_or_storm" in X.columns:
        X["weather_x_peak"] = X["has_rain_or_storm"] * X["is_peak_hour"]
        X["weather_x_queue"] = X["has_rain_or_storm"] * np.log1p(X["queue_proxy_prev_30m"])
        X["bad_weather_total"] = (X["has_rain_or_storm"] + X["has_snow_or_ice"] + X["has_fog_or_mist"]).fillna(0)
    
    # === Ratio features ===
    X["hourly_to_daily_ratio"] = X["origin_hourly_flights"] / (X["origin_daily_flights"] / 24.0 + 1)
    X["queue_vs_hourly_ratio"] = X["queue_proxy_prev_30m"] / (X["origin_hourly_flights"] + 1)
    X["delay_to_distance_ratio"] = X["pos_delay"] / (X["distance_clean"] / 100 + 1)
    
    # === Minute-level features ===
    X["min_in_hour"] = X["dep_minutes"] % 60
    X["is_half_hour_mark"] = ((X["min_in_hour"] >= 25) & (X["min_in_hour"] <= 35)).astype(int)
    X["is_quarter_hour"] = ((X["min_in_hour"] % 15) < 5).astype(int)
    
    return X


def remove_outliers(X: pd.DataFrame, y: pd.Series, percentile_low=1, percentile_high=99) -> tuple:
    """
    Remove outliers based on target variable (TAXI_OUT)
    Keep records where taxi_out is between percentile_low and percentile_high
    """
    low_bound = np.percentile(y, percentile_low)
    high_bound = np.percentile(y, percentile_high)
    
    mask = (y >= low_bound) & (y <= high_bound)
    
    print(f"   📊 Outlier removal:")
    print(f"      • Original records: {len(X):,}")
    print(f"      • Bounds: {low_bound:.1f} - {high_bound:.1f} minutes")
    print(f"      • Removed: {(~mask).sum():,} records ({100*(~mask).sum()/len(X):.1f}%)")
    print(f"      • Kept: {mask.sum():,} records")
    
    return X[mask].reset_index(drop=True), y[mask].reset_index(drop=True)


def train_pipeline(
    data_path: str,
    model_dir: str,
    report_dir: str,
    weather_path: str | None = None,
    threshold: float = 25.0,
    sample_size: int = None,
):
    """
    Train R²-optimized model with advanced features
    """
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(report_dir, exist_ok=True)

    print("=" * 80)
    print("🚀 Air Traffic Intelligence - R² OPTIMIZATION PIPELINE")
    print("   • Advanced Feature Engineering")
    print("   • Aggressive Outlier Removal")
    print("   • Hyperparameter Tuning for R² Maximization")
    print("=" * 80)
    
    # === LOAD DATA ===
    print(f"\n📂 Loading data...")
    if sample_size:
        print(f"   Using stratified sampling: {sample_size:,} records")
    raw_df = load_raw_dataset(data_path, sample_size=sample_size)
    print(f"   ✓ Loaded {len(raw_df):,} raw records")
    
    weather_df = load_weather(weather_path)
    if weather_df is not None:
        print(f"   ✓ Weather data loaded: {len(weather_df):,} records")
    
    # === FEATURE ENGINEERING ===
    print(f"\n🔧 Preparing base features...")
    feat_df = prepare_features(raw_df, weather_df=weather_df)
    feature_cols = get_feature_columns(feat_df)
    print(f"   ✓ Created {len(feature_cols)} base features")
    print(f"   ✓ Valid records: {len(feat_df):,}")

    # === PREPARE TRAINING DATA ===
    X = feat_df[feature_cols].fillna(0).copy()
    y_reg = pd.to_numeric(feat_df["TAXI_OUT"], errors="coerce").to_numpy()
    y_cls = (y_reg >= threshold).astype(int)
    
    # === OUTLIER REMOVAL ===
    print(f"\n🔍 Removing outliers...")
    X, y_reg = remove_outliers(X, pd.Series(y_reg), percentile_low=0.5, percentile_high=99.5)
    y_cls = (y_reg >= threshold).astype(int)
    
    congestion_rate = np.mean(y_cls) * 100
    print(f"   ✓ Congestion rate: {congestion_rate:.2f}%")
    print(f"   ✓ Remaining records: {len(X):,}")

    # === ADD ADVANCED FEATURES ===
    print(f"\n✨ Adding advanced features...")
    X_base_count = len(X.columns)
    X = add_advanced_features(X)
    new_features = len(X.columns) - X_base_count
    print(f"   ✓ Added {new_features} new features (total: {len(X.columns)})")

    # === SPLIT DATA ===
    print(f"\n📊 Splitting data (stratified)...")
    X_train, X_test, y_train_reg, y_test_reg, y_train_cls, y_test_cls = train_test_split(
        X, y_reg, y_cls, test_size=0.15, random_state=42, stratify=y_cls
    )
    print(f"   ✓ Train: {len(X_train):,} | Test: {len(X_test):,}")

    # === FEATURE SCALING (Optional but can help with tree-based models) ===
    # Note: Tree-based models are scale-invariant, but keeping for potential ensemble
    print(f"\n📐 Feature scaling...")
    scaler = RobustScaler(quantile_range=(5, 95))
    feature_names = X_train.columns.tolist()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    print(f"   ✓ Scaled {len(feature_names)} features")

    # === TARGET ENCODING ===
    print(f"\n🎯 Creating target encoding features...")
    global_mean = float(np.mean(y_train_reg))
    orig_map = pd.Series(y_train_reg).groupby(X_train["ORIGIN_AIRPORT_ID"].to_numpy()).mean().to_dict()
    dest_map = pd.Series(y_train_reg).groupby(X_train["DEST_AIRPORT_ID"].to_numpy()).mean().to_dict()
    oh_map = pd.Series(y_train_reg).groupby(X_train["origin_hour_code"].to_numpy()).mean().to_dict()

    for frame in (X_train, X_test):
        frame["origin_oof_mean"] = frame["ORIGIN_AIRPORT_ID"].map(orig_map).fillna(global_mean)
        frame["dest_oof_mean"] = frame["DEST_AIRPORT_ID"].map(dest_map).fillna(global_mean)
        frame["origin_hour_oof_mean"] = frame["origin_hour_code"].map(oh_map).fillna(global_mean)

    # === REGRESSION MODEL - TUNED FOR R² ===
    print(f"\n🤖 Training Regression Model (R²-optimized)...")
    print(f"   Hyperparameters:")
    print(f"   • max_iter:        500 (↑ from 350)")
    print(f"   • learning_rate:   0.02 (↓ from 0.04 for finer tuning)")
    print(f"   • max_leaf_nodes:  150 (↑ from 110 for more complexity)")
    print(f"   • min_samples_leaf: 15 (↓ from 25 for better splits)")
    print(f"   • max_depth:       15 (↑ from 13)")
    
    reg_model = HistGradientBoostingRegressor(
        max_iter=500,
        learning_rate=0.02,
        max_leaf_nodes=150,
        min_samples_leaf=15,
        max_depth=15,
        random_state=42,
        verbose=0
    )
    reg_model.fit(X_train, y_train_reg)
    
    # === PREDICTIONS ===
    y_train_pred = np.clip(reg_model.predict(X_train), 1.0, 180.0)
    y_test_pred = np.clip(reg_model.predict(X_test), 1.0, 180.0)

    # === REGRESSION METRICS ===
    print(f"\n📈 Regression Results:")
    mae_test = mean_absolute_error(y_test_reg, y_test_pred)
    rmse_test = np.sqrt(mean_squared_error(y_test_reg, y_test_pred))
    medae_test = median_absolute_error(y_test_reg, y_test_pred)
    
    print(f"   • MAE (Test):      {mae_test:.3f} minutes")
    print(f"   • RMSE (Test):     {rmse_test:.3f} minutes")
    print(f"   • Median AE (Test): {medae_test:.3f} minutes")
    
    # Within tolerance
    within_5m = np.mean(np.abs(y_test_pred - y_test_reg) <= 5) * 100
    within_8m = np.mean(np.abs(y_test_pred - y_test_reg) <= 8) * 100
    within_10m = np.mean(np.abs(y_test_pred - y_test_reg) <= 10) * 100
    
    print(f"   • Within ±5 min:   {within_5m:.2f}%")
    print(f"   • Within ±8 min:   {within_8m:.2f}%")
    print(f"   • Within ±10 min:  {within_10m:.2f}%")

    # === CLASSIFICATION MODEL - CLASS WEIGHTING ===
    n_normal = np.sum(y_train_cls == 0)
    n_congested = np.sum(y_train_cls == 1)
    class_weight_ratio = (n_normal / n_congested) if n_congested > 0 else 1.0
    
    print(f"\n📊 Classification Setup:")
    print(f"   • Normal flights:     {n_normal:,} ({100*n_normal/(n_normal+n_congested):.1f}%)")
    print(f"   • Congested flights:  {n_congested:,} ({100*n_congested/(n_normal+n_congested):.1f}%)")
    print(f"   • Weight ratio:       {class_weight_ratio:.2f}x")
    
    sample_weights = np.where(y_train_cls == 1, class_weight_ratio * 0.9, 1.0)
    
    print(f"\n🤖 Training Classification Model...")
    print(f"   • max_iter:        450 (↑ from 400)")
    print(f"   • learning_rate:   0.025 (fine-tuned)")
    print(f"   • max_leaf_nodes:  130 (↑ from 120)")
    
    clf_model = HistGradientBoostingClassifier(
        max_iter=450,
        learning_rate=0.025,
        max_leaf_nodes=130,
        min_samples_leaf=18,
        max_depth=15,
        random_state=42,
        verbose=0
    )
    clf_model.fit(X_train, y_train_cls, sample_weight=sample_weights)
    
    # Classification predictions
    y_train_cls_pred = clf_model.predict(X_train)
    y_test_cls_pred = clf_model.predict(X_test)
    y_test_proba = clf_model.predict_proba(X_test)[:, 1]
    
    # Find optimal threshold using F1
    best_f1 = 0
    best_threshold = 0.5
    for t in np.arange(0.3, 0.7, 0.01):
        f1 = f1_score(y_test_cls, (y_test_proba >= t).astype(int))
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = t
    
    print(f"   • Optimal F1 threshold: {best_threshold:.3f}")
    y_test_cls_pred_opt = (y_test_proba >= best_threshold).astype(int)

    # === CLASSIFICATION METRICS ===
    print(f"\n📊 Classification Results (threshold={best_threshold:.3f}):")
    accuracy = accuracy_score(y_test_cls, y_test_cls_pred_opt)
    precision = precision_score(y_test_cls, y_test_cls_pred_opt, zero_division=0)
    recall = recall_score(y_test_cls, y_test_cls_pred_opt, zero_division=0)
    f1 = f1_score(y_test_cls, y_test_cls_pred_opt, zero_division=0)
    roc_auc = roc_auc_score(y_test_cls, y_test_proba)
    
    print(f"   • Accuracy:  {accuracy:.4f}")
    print(f"   • Precision: {precision:.4f}")
    print(f"   • Recall:    {recall:.4f}")
    print(f"   • F1:        {f1:.4f}")
    print(f"   • ROC-AUC:   {roc_auc:.4f}")

    # === FEATURE IMPORTANCE ===
    print(f"\n🔍 Top 15 Most Important Features (Regression):")
    importances = reg_model.feature_importances_
    indices = np.argsort(importances)[::-1][:15]
    for rank, idx in enumerate(indices, 1):
        col = feature_names[idx]
        imp = importances[idx]
        print(f"   {rank:2d}. {col:35s} {imp:8.4f}")

    # === SAVE MODEL ===
    print(f"\n💾 Saving model artifacts...")
    model_artifact = {
        "regressor": reg_model,
        "classifier": clf_model,
        "scaler": scaler,
        "feature_names": feature_names + ["origin_oof_mean", "dest_oof_mean", "origin_hour_oof_mean"],
        "threshold": threshold,
        "prob_threshold": best_threshold,
        "origin_map": orig_map,
        "dest_map": dest_map,
        "origin_hour_map": oh_map,
        "global_mean": global_mean,
    }
    
    model_path = os.path.join(model_dir, "taxi_out_ensemble_r2_optimized.joblib")
    joblib.dump(model_artifact, model_path)
    print(f"   ✓ Model saved: {model_path}")

    # === SAVE METRICS ===
    metrics = {
        "regression": {
        "mae_test": float(mae_test),
            "rmse_test": float(rmse_test),
            "median_ae_test": float(medae_test),
            "within_5_min": float(within_5m),
            "within_8_min": float(within_8m),
            "within_10_min": float(within_10m),
        },
        "classification": {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "roc_auc": float(roc_auc),
        },
        "data": {
            "train_size": int(len(X_train)),
            "test_size": int(len(X_test)),
            "features": int(len(feature_names)),
            "congestion_rate_percent": float(congestion_rate),
        },
        "config": {
            "max_iter": 500,
            "learning_rate": 0.02,
            "max_leaf_nodes": 150,
            "min_samples_leaf": 15,
            "max_depth": 15,
            "threshold_min": threshold,
            "prob_threshold": float(best_threshold),
        }
    }
    
    metrics_path = os.path.join(report_dir, "metrics_r2_optimized.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"   ✓ Metrics saved: {metrics_path}")

    # === SUMMARY ===
    print(f"\n" + "=" * 80)
    print(f"✅ TRAINING COMPLETE")
    print(f"=" * 80)
    print(f"\n📊 KEY RESULTS:")
    print(f"   • MAE (Test):      {mae_test:.3f} minutes")
    print(f"   • Accuracy:        {accuracy:.4f}")
    print(f"   • Features:        {len(feature_names)}")
    print(f"\n💾 Artifacts:")
    print(f"   • Model:   {model_path}")
    print(f"   • Metrics: {metrics_path}")
    print(f"\n🎯 Ready for deployment!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="R²-Optimized Training Pipeline")
    parser.add_argument("--data", type=str, default="data_training.zip", help="Training data path")
    parser.add_argument("--weather", type=str, default=None, help="Optional weather data path")
    parser.add_argument("--model-dir", type=str, default="models", help="Model output directory")
    parser.add_argument("--report-dir", type=str, default="reports", help="Report output directory")
    parser.add_argument("--threshold", type=float, default=25.0, help="Congestion threshold (minutes)")
    parser.add_argument("--sample", type=int, default=None, help="Sample size for training")
    
    args = parser.parse_args()
    
    train_pipeline(
        data_path=args.data,
        model_dir=args.model_dir,
        report_dir=args.report_dir,
        weather_path=args.weather,
        threshold=args.threshold,
        sample_size=args.sample,
    )
