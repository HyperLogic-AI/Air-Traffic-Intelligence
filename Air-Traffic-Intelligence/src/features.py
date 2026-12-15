import numpy as np
import pandas as pd

# Post-departure or arrival columns excluded to prevent Data Leakage
LEAKAGE_COLS = [
    "TAXI_OUT",
    "TAXI_IN",
    "WHEELS_OFF",
    "WHEELS_ON",
    "DEP_TIME",
    "ARR_TIME",
    "ARR_DELAY",
    "ARR_DELAY_NEW",
    "ARR_DELAY_GROUP",
    "AIR_TIME",
    "CANCELLED",
    "FL_DATE",
    "fl_date_str",
    "ORIGIN",
    "DEST",
    "DEP_TIME_BLK",
]


def hhmm_to_minutes(series: pd.Series) -> pd.Series:
    vals = pd.to_numeric(series, errors="coerce").fillna(1200).astype(int)
    hours = (vals // 100) % 24
    mins = vals % 100
    return hours * 60 + mins


def count_past_window(df: pd.DataFrame, window_min: int) -> pd.Series:
    """Count flights in the past window for queue estimation"""
    result = pd.Series(0.0, index=df.index)
    for _, grp in df.groupby(["DAY_OF_MONTH", "ORIGIN_AIRPORT_ID"], sort=False):
        mins = grp["dep_minutes"].to_numpy()
        order = np.argsort(mins)
        sorted_mins = mins[order]
        left_idx = np.searchsorted(sorted_mins, sorted_mins - window_min, side="left")
        right_idx = np.searchsorted(sorted_mins, sorted_mins, side="left")
        counts_sorted = (right_idx - left_idx - 1).clip(min=0)
        unsorted_counts = np.empty_like(counts_sorted)
        unsorted_counts[order] = counts_sorted
        result.loc[grp.index] = unsorted_counts
    return result


def prepare_features(df: pd.DataFrame, weather_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Enhanced feature engineering with better queue modeling and interactions"""
    data = df.copy()
    
    # Filter cancelled and invalid flights
    if "CANCELLED" in data.columns:
        data = data[data["CANCELLED"] == 0].copy()
    if "TAXI_OUT" in data.columns:
        data = data[data["TAXI_OUT"].notna() & (data["TAXI_OUT"] > 0)].copy()

    data = data.reset_index(drop=True)

    # === Time Features ===
    dep_m = hhmm_to_minutes(data["CRS_DEP_TIME"]) if "CRS_DEP_TIME" in data.columns else pd.Series(720, index=data.index)
    arr_m = hhmm_to_minutes(data["CRS_ARR_TIME"]) if "CRS_ARR_TIME" in data.columns else pd.Series(840, index=data.index)
    hour = dep_m // 60

    data["dep_minutes"] = dep_m
    data["arr_minutes"] = arr_m
    data["dep_hour"] = hour.astype(int)
    data["sin_dep"] = np.sin(2.0 * np.pi * dep_m / 1440.0)
    data["cos_dep"] = np.cos(2.0 * np.pi * dep_m / 1440.0)
    data["sin_hour"] = np.sin(2.0 * np.pi * hour / 24.0)
    data["cos_hour"] = np.cos(2.0 * np.pi * hour / 24.0)

    # Enhanced time-of-day features
    hour_float = dep_m / 60.0
    data["is_morning_rush"] = ((hour_float >= 6.5) & (hour_float <= 10.5)).astype(int)
    data["is_evening_rush"] = ((hour_float >= 15.5) & (hour_float <= 21.0)).astype(int)
    data["is_peak_hour"] = (data["is_morning_rush"] | data["is_evening_rush"]).astype(int)
    data["is_midday"] = ((hour_float >= 11.0) & (hour_float <= 15.0)).astype(int)
    data["is_late_night"] = ((hour_float >= 22.0) | (hour_float <= 5.0)).astype(int)
    data["is_weekend"] = data["DAY_OF_WEEK"].isin([6, 7]).astype(int)
    
    # Day of week categories
    data["is_monday"] = (data["DAY_OF_WEEK"] == 1).astype(int)
    data["is_friday"] = (data["DAY_OF_WEEK"] == 5).astype(int)

    # === Delay Features ===
    delay = pd.to_numeric(data["DEP_DELAY"], errors="coerce").fillna(0.0) if "DEP_DELAY" in data.columns else pd.Series(0.0, index=data.index)
    data["dep_delay_clean"] = np.clip(delay, -30.0, 240.0)
    data["pos_delay"] = np.clip(delay, 0.0, 240.0)
    data["log1p_pos_delay"] = np.log1p(data["pos_delay"])
    data["delay_squared"] = data["pos_delay"] ** 2
    data["is_delayed_15"] = (delay >= 15.0).astype(int)
    data["is_delayed_30"] = (delay >= 30.0).astype(int)
    data["is_delayed_60"] = (delay >= 60.0).astype(int)

    # === Distance Features ===
    dist = pd.to_numeric(data["DISTANCE"], errors="coerce").fillna(750.0) if "DISTANCE" in data.columns else pd.Series(750.0, index=data.index)
    data["distance_clean"] = np.clip(dist, 20.0, 5500.0)
    data["log1p_distance"] = np.log1p(data["distance_clean"])
    data["distance_squared"] = (data["distance_clean"] / 1000.0) ** 2
    data["is_short_haul"] = (data["distance_clean"] < 500).astype(int)
    data["is_long_haul"] = (data["distance_clean"] > 2000).astype(int)

    # === Other Delay Components ===
    for col, cap in [("WEATHER_DELAY", 240.0), ("CARRIER_DELAY", 240.0), ("LATE_AIRCRAFT_DELAY", 240.0)]:
        raw_c = pd.to_numeric(data[col], errors="coerce").fillna(0.0) if col in data.columns else pd.Series(0.0, index=data.index)
        data[f"{col.lower()}_clean"] = np.clip(raw_c, 0.0, cap)

    # === Queue and Congestion Features (CRITICAL) ===
    flights_col = "FLIGHTS" if "FLIGHTS" in data.columns else None
    if flights_col is None:
        data["_flt"] = 1.0
        flights_col = "_flt"

    # Daily and hourly flight counts
    origin_day_cnt = data.groupby(["DAY_OF_MONTH", "ORIGIN_AIRPORT_ID"])[flights_col].transform("sum")
    dest_day_cnt = data.groupby(["DAY_OF_MONTH", "DEST_AIRPORT_ID"])[flights_col].transform("sum")
    origin_hour_cnt = data.groupby(["DAY_OF_MONTH", "ORIGIN_AIRPORT_ID", "dep_hour"])[flights_col].transform("sum")

    data["origin_daily_flights"] = origin_day_cnt
    data["dest_daily_flights"] = dest_day_cnt
    data["origin_hourly_flights"] = origin_hour_cnt
    
    # Queue proxy - flights in past time windows (MOST IMPORTANT)
    data["queue_proxy_prev_15m"] = count_past_window(data, 15)
    data["queue_proxy_prev_30m"] = count_past_window(data, 30)
    data["queue_proxy_prev_60m"] = count_past_window(data, 60)
    data["queue_proxy_prev_90m"] = count_past_window(data, 90)
    
    # Enhanced congestion metrics
    data["origin_congestion_ratio"] = origin_hour_cnt / (origin_day_cnt / 24.0 + 1.0)
    data["queue_density_30m"] = data["queue_proxy_prev_30m"] / 30.0
    data["queue_acceleration"] = (data["queue_proxy_prev_15m"] * 2.0) - data["queue_proxy_prev_30m"]
    
    # Critical interaction: delay × queue
    data["delay_x_queue_15m"] = data["pos_delay"] * np.log1p(data["queue_proxy_prev_15m"])
    data["delay_x_queue_30m"] = data["pos_delay"] * np.log1p(data["queue_proxy_prev_30m"])
    data["delay_x_queue_60m"] = data["pos_delay"] * np.log1p(data["queue_proxy_prev_60m"])
    
    # Peak hour × queue interaction
    data["peak_x_queue"] = data["is_peak_hour"] * np.log1p(data["queue_proxy_prev_30m"])
    
    # Create categorical codes for target encoding
    oh_key = data["ORIGIN_AIRPORT_ID"].astype(str) + "_" + data["dep_hour"].astype(str)
    data["origin_hour_code"] = oh_key.astype("category").cat.codes
    
    od_key = data["ORIGIN_AIRPORT_ID"].astype(str) + "_" + data["DEST_AIRPORT_ID"].astype(str)
    data["od_pair_code"] = od_key.astype("category").cat.codes
    
    if "OP_UNIQUE_CARRIER" in data.columns:
        carrier_key = data["OP_UNIQUE_CARRIER"].astype(str)
    else:
        carrier_key = pd.Series("XX", index=data.index)
    data["carrier_code"] = pd.Categorical(carrier_key).codes

    # === Weather Integration ===
    if weather_df is not None and not weather_df.empty and "ORIGIN" in data.columns and "FL_DATE" in data.columns:
        data["fl_date_str"] = pd.to_datetime(data["FL_DATE"], errors="coerce").dt.strftime("%Y-%m-%d")
        merged = data.merge(weather_df, on=["ORIGIN", "fl_date_str", "dep_hour"], how="left")
        
        # Fill weather nulls
        merged["wind_knots"] = merged["wind_knots"].fillna(0.0)
        merged["wind_gust_knots"] = merged["wind_gust_knots"].fillna(0.0)
        merged["visibility_mi"] = merged["visibility_mi"].fillna(10.0)
        merged["temp_f"] = merged["temp_f"].fillna(35.0)
        merged["has_snow_or_ice"] = merged["has_snow_or_ice"].fillna(0).astype(int)
        merged["has_rain_or_storm"] = merged["has_rain_or_storm"].fillna(0).astype(int)
        merged["has_fog_or_mist"] = merged["has_fog_or_mist"].fillna(0).astype(int)
        merged["low_visibility_flag"] = merged["low_visibility_flag"].fillna(0).astype(int)
        merged["strong_wind_flag"] = merged["strong_wind_flag"].fillna(0).astype(int)
        
        # Weather interactions
        merged["weather_x_queue"] = (merged["wind_knots"] + 10.0 * merged["has_snow_or_ice"]) * np.log1p(merged["queue_proxy_prev_30m"])
        merged["bad_weather_total"] = merged["has_snow_or_ice"] + merged["has_rain_or_storm"] + merged["low_visibility_flag"]
        
        data = merged

    # === Select Features ===
    keep_cols = [
        "MONTH", "DAY_OF_MONTH", "DAY_OF_WEEK",
        "ORIGIN_AIRPORT_ID", "ORIGIN_CITY_MARKET_ID",
        "DEST_AIRPORT_ID", "DEST_CITY_MARKET_ID",
        "dep_minutes", "arr_minutes", "dep_hour",
        "sin_dep", "cos_dep", "sin_hour", "cos_hour",
        "is_morning_rush", "is_evening_rush", "is_peak_hour", "is_midday", "is_late_night",
        "is_weekend", "is_monday", "is_friday",
        "dep_delay_clean", "pos_delay", "log1p_pos_delay", "delay_squared",
        "is_delayed_15", "is_delayed_30", "is_delayed_60",
        "distance_clean", "log1p_distance", "distance_squared",
        "is_short_haul", "is_long_haul",
        "weather_delay_clean", "carrier_delay_clean", "late_aircraft_delay_clean",
        "origin_daily_flights", "dest_daily_flights", "origin_hourly_flights",
        "queue_proxy_prev_15m", "queue_proxy_prev_30m", "queue_proxy_prev_60m", "queue_proxy_prev_90m",
        "origin_congestion_ratio", "queue_density_30m", "queue_acceleration",
        "delay_x_queue_15m", "delay_x_queue_30m", "delay_x_queue_60m",
        "peak_x_queue",
        "origin_hour_code", "od_pair_code", "carrier_code",
    ]
    
    # Add weather features if available
    wx_cols = [
        "wind_knots", "wind_gust_knots", "visibility_mi", "temp_f",
        "has_snow_or_ice", "has_rain_or_storm", "has_fog_or_mist",
        "low_visibility_flag", "strong_wind_flag", "weather_x_queue", "bad_weather_total",
    ]
    for c in wx_cols:
        if c in data.columns:
            keep_cols.append(c)
    
    if "TAXI_OUT" in data.columns:
        keep_cols.append("TAXI_OUT")
    
    return data[keep_cols].copy()


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return all feature columns excluding target and leakage columns"""
    return [c for c in df.columns if c not in LEAKAGE_COLS]
