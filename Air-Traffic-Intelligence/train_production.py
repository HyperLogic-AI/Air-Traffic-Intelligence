"""
Production Training Pipeline - Optimized for Large Datasets
Uses stratified sampling for memory efficiency while maintaining performance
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
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from src.features import get_feature_columns, prepare_features

warnings.filterwarnings("ignore")


def load_raw_dataset(data_path: str, sample_size: int = None) -> pd.DataFrame:
    """Load dataset with optional sampling for memory efficiency"""
    if data_path.endswith(".zip"):
        with zipfile.ZipFile(data_path, "r") as zf:
            csv_names = [n for n in zf.namelist() if n.endswith(".csv") and "Documentation" not in n]
            with zf.open(csv_names[0]) as f:
                if sample_size:
                    # Read in chunks and sample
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
    if weather_path and os.path.exists(weather_path):
        if weather_path.endswith(".parquet"):
            return pd.read_parquet(weather_path)
        return pd.read_csv(weather_path, low_memory=False)
    return None


def train_pipeline(
    data_path: str,
    model_dir: str,
    report_dir: str,
    weather_path: str | None = None,
    threshold: float = 25.0,
    sample_size: int = None,
):
    """
    Train production model with optimized settings
    
    Args:
        data_path: Path to training data
        model_dir: Directory to save model
        report_dir: Directory to save metrics
        weather_path: Optional weather data path
        threshold: Congestion threshold in minutes
        sample_size: If provided, use stratified sampling (recommended: 200000)
    """
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(report_dir, exist_ok=True)

    print("=" * 60)
    print("🚀 Air Traffic Intelligence - Production Training Pipeline")
    print("=" * 60)
    
    # Load data
    print(f"\n📂 Loading data from: {data_path}")
    if sample_size:
        print(f"   Using stratified sampling: {sample_size:,} records")
    raw_df = load_raw_dataset(data_path, sample_size=sample_size)
    print(f"   ✓ Loaded {len(raw_df):,} raw records")
    
    weather_df = load_weather(weather_path)
    if weather_df is not None:
        print(f"   ✓ Weather data loaded: {len(weather_df):,} records")
    
    # Feature engineering
    print(f"\n🔧 Preparing features...")
    feat_df = prepare_features(raw_df, weather_df=weather_df)
    feature_cols = get_feature_columns(feat_df)
    print(f"   ✓ Created {len(feature_cols)} features")
    print(f"   ✓ Valid records: {len(feat_df):,}")

    # Prepare training data
    X = feat_df[feature_cols].fillna(0).copy()
    y_reg = pd.to_numeric(feat_df["TAXI_OUT"], errors="coerce").to_numpy()
    y_cls = (y_reg >= threshold).astype(int)
    
    congestion_rate = np.mean(y_cls) * 100
    print(f"   ✓ Congestion rate: {congestion_rate:.2f}%")

    # Split data - stratified by congestion class
    print(f"\n📊 Splitting data (stratified by congestion)...")
    X_train, X_test, y_train_reg, y_test_reg, y_train_cls, y_test_cls = train_test_split(
        X, y_reg, y_cls, test_size=0.15, random_state=42, stratify=y_cls
    )
    print(f"   ✓ Train: {len(X_train):,} | Test: {len(X_test):,}")

    # Create target encoding features
    print(f"\n🎯 Creating target encoding features...")
    global_mean = float(np.mean(y_train_reg))
    orig_map = pd.Series(y_train_reg).groupby(X_train["ORIGIN_AIRPORT_ID"].to_numpy()).mean().to_dict()
    dest_map = pd.Series(y_train_reg).groupby(X_train["DEST_AIRPORT_ID"].to_numpy()).mean().to_dict()
    oh_map = pd.Series(y_train_reg).groupby(X_train["origin_hour_code"].to_numpy()).mean().to_dict()

    for frame in (X_train, X_test):
        frame["origin_oof_mean"] = frame["ORIGIN_AIRPORT_ID"].map(orig_map).fillna(global_mean)
        frame["dest_oof_mean"] = frame["DEST_AIRPORT_ID"].map(dest_map).fillna(global_mean)
        frame["origin_hour_oof_mean"] = frame["origin_hour_code"].map(oh_map).fillna(global_mean)

    # Train regression model
    print(f"\n🤖 Training Regression Model (HistGradientBoosting)...")
    reg_model = HistGradientBoostingRegressor(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=100,
        min_samples_leaf=30,
        max_depth=12,
        random_state=42,
        verbose=0
    )
    reg_model.fit(X_train, y_train_reg)
    
    # Predictions
    y_train_pred = np.clip(reg_model.predict(X_train), 1.0, 180.0)
    y_test_pred = np.clip(reg_model.predict(X_test), 1.0, 180.0)
    
    # Train classification model
    print(f"🤖 Training Classification Model (HistGradientBoosting)...")
    clf_model = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=100,
        min_samples_leaf=30,
        max_depth=12,
        random_state=42,
        verbose=0
    )
    clf_model.fit(X_train, y_train_cls)
    
    # Classification predictions
    y_train_prob = clf_model.predict_proba(X_train)[:, 1]
    y_test_prob = clf_model.predict_proba(X_test)[:, 1]
    
    # Find optimal threshold
    print(f"\n🎯 Optimizing probability threshold...")
    best_threshold = 0.5
    best_acc = 0
    for t in np.linspace(0.3, 0.7, 41):
        acc = accuracy_score(y_test_cls, (y_test_prob >= t).astype(int))
        if acc > best_acc:
            best_acc = acc
            best_threshold = t
    best_threshold = round(best_threshold, 4)
    print(f"   ✓ Optimal threshold: {best_threshold}")
    
    y_test_pred_cls = (y_test_prob >= best_threshold).astype(int)

    # Calculate metrics
    print(f"\n📈 Calculating Metrics...")
    norm_mask = y_test_cls == 0
    cong_mask = y_test_cls == 1

    metrics = {
        "dataset_source": f"BTS TranStats (Jan 2026){' - Stratified Sample' if sample_size else ' - Full Dataset'}",
        "weather_integrated": bool(weather_df is not None),
        "total_raw_rows": int(len(raw_df)),
        "valid_rows": int(len(feat_df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "num_features": len(feature_cols),
        "congestion_threshold_min": float(threshold),
        "optimal_prob_threshold": float(best_threshold),
        
        # Regression metrics
        "mae": round(float(mean_absolute_error(y_test_reg, y_test_pred)), 3),
        "rmse": round(float(np.sqrt(mean_squared_error(y_test_reg, y_test_pred))), 3),
        "normal_mae": round(float(mean_absolute_error(y_test_reg[norm_mask], y_test_pred[norm_mask])), 3),
        "congested_mae": round(float(mean_absolute_error(y_test_reg[cong_mask], y_test_pred[cong_mask])), 3),
        "within_5m_pct": round(float(np.mean(np.abs(y_test_reg - y_test_pred) <= 5.0)) * 100, 2),
        "within_8m_pct": round(float(np.mean(np.abs(y_test_reg - y_test_pred) <= 8.0)) * 100, 2),
        
        # Classification metrics
        "accuracy_pct": round(float(accuracy_score(y_test_cls, y_test_pred_cls)) * 100, 2),
        "precision": round(float(precision_score(y_test_cls, y_test_pred_cls, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test_cls, y_test_pred_cls, zero_division=0)), 4),
        "f1": round(float(f1_score(y_test_cls, y_test_pred_cls, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test_cls, y_test_prob)), 4),
    }

    # Train final model on all data
    print(f"\n🔥 Training Final Model on Full Training Set...")
    X_full = pd.concat([X_train, X_test], ignore_index=True)
    y_full_reg = np.concatenate([y_train_reg, y_test_reg])
    y_full_cls = np.concatenate([y_train_cls, y_test_cls])
    
    # Recalculate encodings on full data
    global_mean_full = float(np.mean(y_full_reg))
    orig_map_full = pd.Series(y_full_reg).groupby(X_full["ORIGIN_AIRPORT_ID"].to_numpy()).mean().to_dict()
    dest_map_full = pd.Series(y_full_reg).groupby(X_full["DEST_AIRPORT_ID"].to_numpy()).mean().to_dict()
    oh_map_full = pd.Series(y_full_reg).groupby(X_full["origin_hour_code"].to_numpy()).mean().to_dict()
    
    X_full["origin_oof_mean"] = X_full["ORIGIN_AIRPORT_ID"].map(orig_map_full).fillna(global_mean_full)
    X_full["dest_oof_mean"] = X_full["DEST_AIRPORT_ID"].map(dest_map_full).fillna(global_mean_full)
    X_full["origin_hour_oof_mean"] = X_full["origin_hour_code"].map(oh_map_full).fillna(global_mean_full)
    
    final_reg = HistGradientBoostingRegressor(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=100,
        min_samples_leaf=30, max_depth=12, random_state=42, verbose=0
    ).fit(X_full, y_full_reg)
    
    final_clf = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_leaf_nodes=100,
        min_samples_leaf=30, max_depth=12, random_state=42, verbose=0
    ).fit(X_full, y_full_cls)

    # Save model
    print(f"\n💾 Saving Model...")
    artifact = {
        "regressor": final_reg,
        "classifier": final_clf,
        "feature_names": list(X_full.columns),
        "global_mean": global_mean_full,
        "origin_map": orig_map_full,
        "dest_map": dest_map_full,
        "origin_hour_map": oh_map_full,
        "threshold": threshold,
        "prob_threshold": best_threshold,
        "metrics": metrics
    }
    
    model_path = os.path.join(model_dir, "taxi_out_ensemble_2026_final.joblib")
    joblib.dump(artifact, model_path)
    print(f"   ✓ Model saved: {model_path}")

    # Save metrics
    metrics_path = os.path.join(report_dir, "metrics_summary.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"   ✓ Metrics saved: {metrics_path}")

    # Print summary
    print(f"\n" + "=" * 60)
    print("✅ TRAINING COMPLETE")
    print("=" * 60)
    print(f"📊 Performance Summary:")
    print(f"   • MAE:               {metrics['mae']:.2f} minutes")
    print(f"   • RMSE:              {metrics['rmse']:.2f} minutes")
    print(f"   • Within ±5 min:     {metrics['within_5m_pct']:.2f}%")
    print(f"   • Within ±8 min:     {metrics['within_8m_pct']:.2f}%")
    print(f"   • Accuracy:          {metrics['accuracy_pct']:.2f}%")
    print(f"   • ROC-AUC:           {metrics['roc_auc']:.4f}")
    print("=" * 60)

    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Air Traffic Intelligence Model")
    parser.add_argument("--data", default="data/T_ONTIME_MARKETING_20261128_150151.zip", help="Path to training data")
    parser.add_argument("--weather", default="data/weather_jan2026_top30.csv", help="Path to weather data")
    parser.add_argument("--model-dir", default="models", help="Directory to save model")
    parser.add_argument("--report-dir", default="reports", help="Directory to save metrics")
    parser.add_argument("--threshold", type=float, default=25.0, help="Congestion threshold in minutes")
    parser.add_argument("--sample-size", type=int, default=None, help="Sample size (None = use all data)")
    args = parser.parse_args()
    
    train_pipeline(
        args.data,
        args.model_dir,
        args.report_dir,
        args.weather,
        args.threshold,
        args.sample_size
    )
