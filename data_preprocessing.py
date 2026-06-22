"""
data_preprocessing.py
=====================
Generates synthetic historical sales data and performs full preprocessing:
  - handles missing values
  - removes outliers
  - engineers date features
  - scales numerical columns
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import warnings
warnings.filterwarnings("ignore")

# ── reproducibility ──────────────────────────────────────────────────────────
np.random.seed(42)

# ── 1. Generate synthetic historical sales dataset ───────────────────────────
def generate_dataset(n_days: int = 730) -> pd.DataFrame:
    dates = pd.date_range(start="2022-01-01", periods=n_days, freq="D")

    trend     = np.linspace(200, 500, n_days)
    seasonal  = 50 * np.sin(2 * np.pi * np.arange(n_days) / 365)
    weekly    = 20 * np.sin(2 * np.pi * np.arange(n_days) / 7)
    noise     = np.random.normal(0, 15, n_days)
    sales     = trend + seasonal + weekly + noise

    df = pd.DataFrame({
        "date":        dates,
        "sales":       np.round(sales, 2),
        "temperature": np.round(20 + 15 * np.sin(2 * np.pi * np.arange(n_days) / 365)
                                + np.random.normal(0, 3, n_days), 1),
        "marketing_spend": np.round(np.random.uniform(100, 500, n_days), 2),
        "day_of_week": dates.dayofweek,
        "is_holiday":  np.random.choice([0, 1], n_days, p=[0.95, 0.05]),
    })

    # inject ~3 % missing values and a handful of outliers
    mask = np.random.random(n_days) < 0.03
    df.loc[mask, "sales"] = np.nan
    outlier_idx = np.random.choice(n_days, 10, replace=False)
    df.loc[outlier_idx, "sales"] = df["sales"].mean() + np.random.uniform(200, 400, 10)

    return df


# ── 2. Preprocessing pipeline ────────────────────────────────────────────────
def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # --- missing values ---
    print(f"  Missing values before: {df['sales'].isna().sum()}")
    df["sales"] = df["sales"].interpolate(method="linear").ffill().bfill()
    print(f"  Missing values after : {df['sales'].isna().sum()}")

    # --- outlier removal (IQR) ---
    Q1, Q3 = df["sales"].quantile(0.25), df["sales"].quantile(0.75)
    IQR = Q3 - Q1
    before = len(df)
    df = df[(df["sales"] >= Q1 - 1.5 * IQR) & (df["sales"] <= Q3 + 1.5 * IQR)]
    print(f"  Outliers removed     : {before - len(df)}")

    # --- feature engineering ---
    df["month"]       = df["date"].dt.month
    df["quarter"]     = df["date"].dt.quarter
    df["day_of_year"] = df["date"].dt.dayofyear
    df["week_of_year"]= df["date"].dt.isocalendar().week.astype(int)
    df["year"]        = df["date"].dt.year
    df["lag_7"]       = df["sales"].shift(7)
    df["lag_30"]      = df["sales"].shift(30)
    df["rolling_7"]   = df["sales"].rolling(7).mean()
    df["rolling_30"]  = df["sales"].rolling(30).mean()
    df.dropna(inplace=True)

    # --- scale numerical features ---
    num_cols = ["temperature", "marketing_spend", "lag_7", "lag_30",
                "rolling_7", "rolling_30"]
    scaler = MinMaxScaler()
    df[num_cols] = scaler.fit_transform(df[num_cols])

    return df.reset_index(drop=True)


# ── main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=== Data Generation ===")
    raw = generate_dataset()
    raw.to_csv("data/raw_sales_data.csv", index=False)
    print(f"  Raw dataset shape    : {raw.shape}")

    print("\n=== Preprocessing ===")
    clean = preprocess(raw)
    clean.to_csv("data/processed_sales_data.csv", index=False)
    print(f"  Processed shape      : {clean.shape}")
    print("\nSample:\n", clean.head(3).to_string(index=False))
    print("\n✅  Data saved to data/")
