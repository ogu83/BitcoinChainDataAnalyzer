#!/usr/bin/env python3
import os
import json
import math
import argparse
from pathlib import Path
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd

# Try LightGBM, otherwise fallback to HistGradientBoostingRegressor
USING_LGBM = True
try:
    from lightgbm import LGBMRegressor
except Exception:
    USING_LGBM = False
    from sklearn.experimental import enable_hist_gradient_boosting  # noqa: F401
    from sklearn.ensemble import HistGradientBoostingRegressor as LGBMRegressor  # type: ignore

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def infer_series_from_json(obj: Dict[str, Any]) -> Tuple[pd.Series, str]:
    """
    Parse common Blockchain.com JSON format like:
    {"status":"ok","name":"Market Price (USD)","unit":"USD","period":"day",
     "values":[{"x":1406073600,"y":589.75}, ...]}
    Returns (Series indexed by datetime[ns, UTC], metric_name).
    """
    if isinstance(obj, dict) and "values" in obj and isinstance(obj["values"], list):
        name = obj.get("name") or obj.get("unit") or "value"
        # Some files may have {"x": unix_ts, "y": number}, ensure both exist
        xs, ys = [], []
        for row in obj["values"]:
            if not isinstance(row, dict):
                continue
            x = row.get("x")
            y = row.get("y")
            if x is None or y is None:
                continue
            try:
                # x can be seconds since epoch
                ts = pd.to_datetime(int(x), unit="s", utc=True, errors="coerce")
            except Exception:
                # fallback if it's already isoformat or ms
                try:
                    ts = pd.to_datetime(x, utc=True, errors="coerce")
                except Exception:
                    ts = pd.NaT
            if pd.isna(ts):
                continue
            try:
                y = float(y)
            except Exception:
                # skip non-numeric
                continue
            xs.append(ts)
            ys.append(y)
        s = pd.Series(ys, index=pd.DatetimeIndex(xs, name="timestamp")).sort_index()
        return s, name
    # If it's a list of dicts or different shape, try to coerce generically
    if isinstance(obj, list):
        # attempt keys 'time'/'date' and 'value'
        xs, ys = [], []
        for row in obj:
            if not isinstance(row, dict):
                continue
            x = row.get("x") or row.get("time") or row.get("date") or row.get("timestamp")
            y = row.get("y") or row.get("value") or row.get("v") or row.get("close")
            if x is None or y is None:
                continue
            ts = pd.to_datetime(x, utc=True, errors="coerce")
            if pd.isna(ts):
                continue
            try:
                y = float(y)
            except Exception:
                continue
            xs.append(ts)
            ys.append(y)
        s = pd.Series(ys, index=pd.DatetimeIndex(xs, name="timestamp")).sort_index()
        return s, "value"
    raise ValueError("Unrecognized JSON schema")


def load_all_series(data_dir: Path) -> pd.DataFrame:
    frames: List[pd.Series] = []
    names: List[str] = []
    for p in sorted(data_dir.glob("*.json")):
        try:
            with p.open("r", encoding="utf-8") as f:
                obj = json.load(f)
            s, inferred_name = infer_series_from_json(obj)
            # Use filename (without extension) as canonical column name
            col = p.stem.replace("-", "_")
            # If name duplicates, keep filename-based
            s.name = col
            frames.append(s)
            names.append(col)
            print(f"Loaded {p.name:40s} -> {col:30s} with {s.size} rows")
        except Exception as e:
            print(f"[WARN] Skipping {p.name}: {e}")
    if not frames:
        raise RuntimeError("No valid JSON series were loaded.")
    df = pd.concat(frames, axis=1).sort_index()
    # Drop exact duplicate columns (rare)
    df = df.loc[:, ~df.columns.duplicated()]
    return df


def build_features(df: pd.DataFrame, target_col: str, horizon: int = 1) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Create a supervised learning dataset predicting target at t+horizon
    using contemporaneous metrics and a few lag/rolling features.
    """
    # Ensure daily frequency (fill missing days). Forward-fill reasonable economic series.
    daily = df.copy()
    daily.index = daily.index.tz_convert("UTC")
    daily = daily[~daily.index.duplicated(keep="first")]
    daily = daily.asfreq("D")
    daily = daily.ffill()

    # Basic lags for each feature (including the target)
    for lag in [1, 2, 7, 14, 30]:
        daily = daily.join(daily.shift(lag).add_suffix(f"_lag{lag}"))

    # Rolling stats for the target
    for win in [7, 14, 30, 60, 90]:
        daily[f"{target_col}_rollmean_{win}"] = daily[target_col].rolling(win).mean()
        daily[f"{target_col}_rollstd_{win}"] = daily[target_col].rolling(win).std()

    # Target is next-day (horizon) value
    y = daily[target_col].shift(-horizon).rename(f"{target_col}_t_plus_{horizon}")

    X = daily.drop(columns=[c for c in daily.columns if c == y.name], errors="ignore")

    # Drop rows with any NaNs after feature engineering
    valid = X.join(y).dropna()
    X = valid.drop(columns=[y.name])
    y = valid[y.name]
    return X, y


def evaluate_and_plot(y_true: pd.Series, y_pred: np.ndarray, out_png: Path, title: str = "Market Price: Actual vs Predicted") -> Dict[str, float]:
    mae = mean_absolute_error(y_true, y_pred)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    # Avoid divide-by-zero in MAPE
    eps = 1e-8
    mape = float(np.mean(np.abs((y_true.values - y_pred) / np.maximum(np.abs(y_true.values), eps))) * 100.0)
    r2 = r2_score(y_true, y_pred)

    # Plot
    fig = plt.figure(figsize=(12, 5), dpi=150)
    plt.plot(y_true.index, y_true.values, label="Actual")
    plt.plot(y_true.index, y_pred, label="Predicted")
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Price (USD)")
    plt.legend()
    plt.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)

    return {"MAE": mae, "RMSE": rmse, "MAPE_%": mape, "R2": r2}


def main():
    parser = argparse.ArgumentParser(description="Train LightGBM to predict next-day Bitcoin market price.")
    parser.add_argument("--data_dir", type=str, default="/mnt/data", help="Directory with *.json data files.")
    parser.add_argument("--target", type=str, default="market_price", help="Target column base name (from filename stem).")
    parser.add_argument("--horizon", type=int, default=1, help="Forecast horizon in days (default: 1 day ahead).")
    parser.add_argument("--test_size", type=float, default=0.2, help="Fraction for chronological holdout.")
    parser.add_argument("--out_png", type=str, default="/mnt/data/market_price_prediction.png", help="Output PNG path.")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    df = load_all_series(data_dir)

    target_col = args.target
    if target_col not in df.columns:
        # Try to find a close match (e.g., "market-price" -> "market_price")
        candidates = [c for c in df.columns if "market" in c and "price" in c]
        if candidates:
            target_col = candidates[0]
            print(f"[INFO] Target column '{args.target}' not found; using '{target_col}'")
        else:
            raise KeyError(f"Target column '{args.target}' not present in data columns: {list(df.columns)[:10]} ...")

    X, y = build_features(df, target_col=target_col, horizon=args.horizon)

    # Chronological split
    split_idx = int((1.0 - args.test_size) * len(X))
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    print(f"Train samples: {len(X_train):,} | Test samples: {len(X_test):,}")
    # Simple numeric feature selection (drop any non-numeric, if present)
    X_train = X_train.select_dtypes(include=[np.number])
    X_test = X_test.select_dtypes(include=[np.number])

    # A small, sensible default config for tabular time-series features
    if USING_LGBM:
        model = LGBMRegressor(
            n_estimators=1000,
            learning_rate=0.03,
            max_depth=-1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
            reg_lambda=1.0,
        )
    else:
        # HistGradientBoosting has similar behavior; parameters adapted
        model = LGBMRegressor(
            max_depth=None,
            learning_rate=0.05,
            max_iter=1000,
            l2_regularization=0.0,
            random_state=42
        )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = evaluate_and_plot(y_test, y_pred, out_png=Path(args.out_png))
    print(json.dumps({"using_lightgbm": USING_LGBM, "metrics": metrics, "target_col": target_col}, indent=2))


if __name__ == "__main__":
    main()
