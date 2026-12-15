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
    
