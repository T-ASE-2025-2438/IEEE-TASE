# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

# =====================
# Configuration (modify if needed)
# =====================
INPUT_PATH = "Wind.xlsx"              # Supports .xlsx or .csv (no header, each row = 5-minute data)
N_SITES = 18                          # Use the first N columns as sites
FREQ_MIN = 5                          # Original time resolution = 5 minutes
START_TIME = "2000-01-01 00:00:00"    # Start time for synthetic index (file has no timestamp column)
HORIZON_H = 24                        # Forecast 24 hours
TRAIN_DAYS = 180                      # Training window (days)
VALID_DAYS = 7                        # Validation window (days)
OUTPUT_FORECAST_CSV = "forecast_next24h_18sites.csv"

# =====================
# Read and preprocess
# =====================
def read_table_auto(path: str) -> pd.DataFrame:
    """Automatically read Excel/CSV (no header), keep only the first N_SITES numeric columns."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {path}")

    # Check if .xlsx (zip header PK or suffix)
    with open(path, "rb") as f:
        head = f.read(4)
    is_xlsx = (head[:2] == b"PK") or p.suffix.lower() == ".xlsx"

    if is_xlsx:
        try:
            df = pd.read_excel(path, header=None, engine="openpyxl")
        except ImportError as e:
            raise RuntimeError("openpyxl is required (pip install openpyxl) to read .xlsx files") from e
        except ValueError:
            # If the file has a header, fallback to default parsing
            df = pd.read_excel(path, engine="openpyxl")
    else:
        # Try reading CSV with common encodings
        for enc in ["utf-8-sig", "gb18030", "gbk", "cp1252", "latin1"]:
            try:
                df = pd.read_csv(path, header=None, encoding=enc)
                break
            except UnicodeDecodeError:
                continue
        else:
            # Fallback: ignore decoding errors
            df = pd.read_csv(path, header=None, encoding="gb18030", encoding_errors="ignore")

    if df.shape[1] < N_SITES:
        raise ValueError(f"Not enough columns: found {df.shape[1]}, expected at least {N_SITES}")

    df = df.iloc[:, :N_SITES].copy()
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # Check for empty columns
    empty_cols = [c for c in df.columns if df[c].isna().all()]
    if empty_cols:
        raise ValueError(f"The following columns are all NaN, please check source file: {empty_cols}")

    return df

# =====================
# Feature engineering
# =====================
def make_calendar_features(idx: pd.DatetimeIndex) -> pd.DataFrame:
    df = pd.DataFrame(index=idx)
    df["hour"] = idx.hour
    df["dow"] = idx.dayofweek
    df["hour_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["dow_sin"]  = np.sin(2 * np.pi * df["dow"] / 7)
    df["dow_cos"]  = np.cos(2 * np.pi * df["dow"] / 7)
    return df[["hour_sin","hour_cos","dow_sin","dow_cos"]]

def add_lag_features(s: pd.Series, lags: list[int], roll_windows: list[int]) -> pd.DataFrame:
    out = pd.DataFrame(index=s.index)
    for L in lags:
        out[f"lag_{L}"] = s.shift(L)
    for W in roll_windows:
        out[f"rollmean_{W}"] = s.shift(1).rolling(W, min_periods=max(1, W//3)).mean()
        out[f"rollstd_{W}"]  = s.shift(1).rolling(W, min_periods=max(1, W//3)).std()
    return out

# =====================
# Modeling and rolling forecast for a single site
# =====================
def train_one_site(hourly: pd.Series, horizon=24, train_days=180, valid_days=7):
    hourly = hourly.asfreq("1H")  # Ensure hourly frequency
    last_time = hourly.index.max()
    start_time = last_time - pd.Timedelta(days=train_days + valid_days)
    train_valid = hourly.loc[start_time:]

    lags = [1,2,3,6,12,24,48,72,168]
    rolls = [3,6,12,24,72]

    X_lag = add_lag_features(train_valid, lags, rolls)
    cal = make_calendar_features(train_valid.index)
    X = pd.concat([X_lag, cal], axis=1)
    y = train_valid

    data = pd.concat([X, y.rename("y")], axis=1).dropna()
    if len(data) < 200:
        # Not enough data, fallback to 24-hour mean
        future_idx = pd.date_range(last_time + pd.Timedelta(hours=1),
                                   periods=horizon, freq="1H")
        naive = [hourly.iloc[-24:].mean()] * horizon
        return pd.Series(naive, index=future_idx, name=hourly.name)

    # Simple time-based split (validation window not used explicitly)
    split_time = last_time - pd.Timedelta(days=valid_days)
    train_df = data.loc[:split_time]
    Xtr, ytr = train_df.drop(columns="y"), train_df["y"]

    model = GradientBoostingRegressor(
        n_estimators=400,
        learning_rate=0.03,
        max_depth=3,
        subsample=0.8,
        random_state=42
    )
    model.fit(Xtr, ytr)

    # Step-by-step rolling forecast
    future_index = pd.date_range(last_time + pd.Timedelta(hours=1),
                                 periods=horizon, freq="1H")
    history = hourly.copy()
    preds = []

    for t in future_index:
        # Key: use reindex([t]) to create a placeholder for the future timestamp
        lagged = add_lag_features(history, lags, rolls)
        Xi = pd.concat([
            lagged.reindex([t]),  # Future timestamp placeholder
            make_calendar_features(pd.DatetimeIndex([t]))
        ], axis=1)

        # Handle NaNs (normal for early steps)
        if Xi.isna().any(axis=None):
            yhat = history.iloc[-24:].mean()
        else:
            yhat = float(model.predict(Xi)[0])

        yhat = max(yhat, 0.0)  # Power output cannot be negative
        preds.append(yhat)
        history.loc[t] = yhat   # Add prediction for use in next step lags

    return pd.Series(preds, index=future_index, name=hourly.name)

# =====================
# Main process
# =====================
def main():
    # 1) Read raw 5-minute data (no header)
    df5 = read_table_auto(INPUT_PATH)

    # 2) Create synthetic time index (file has no time column)
    time_index = pd.date_range(start=START_TIME, periods=len(df5), freq=f"{FREQ_MIN}T")
    df5.index = time_index

    # 3) Standardize column names
    df5.columns = [f"site{i+1}" for i in range(N_SITES)]

    # 4) Aggregate to hourly mean
    dfh = df5.resample("1H").mean()

    # 5) Forecast 24 hours ahead for each site
    all_forecasts = []
    for col in dfh.columns:
        fc = train_one_site(dfh[col], HORIZON_H, TRAIN_DAYS, VALID_DAYS)
        fc.name = col
        all_forecasts.append(fc)
        print(f"[Completed] {col} forecast")

    # 6) Combine and save
    fc_mat = pd.concat(all_forecasts, axis=1)
    print("\n==== 24-hour forecast matrix (24 rows × 18 columns) ====\n")
    print(fc_mat)

    fc_mat.to_csv(OUTPUT_FORECAST_CSV, float_format="%.4f", encoding="utf-8-sig")
    print(f"\n Forecast results saved to: {OUTPUT_FORECAST_CSV}")

if __name__ == "__main__":
    main()
