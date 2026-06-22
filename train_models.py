"""
train_models.py
===============
Trains and evaluates three models on the processed sales data:
  1. Linear Regression   (baseline)
  2. Random Forest       (ensemble)
  3. ARIMA               (time-series)

Saves trained model objects and metrics to models/ and outputs/.
"""

import pandas as pd
import numpy as np
import json, pickle, warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model    import LinearRegression
from sklearn.ensemble        import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics         import mean_absolute_error, mean_squared_error, r2_score
from statsmodels.tsa.arima.model import ARIMA


# ── helpers ───────────────────────────────────────────────────────────────────
FEATURES = [
    "day_of_year", "week_of_year", "month", "quarter", "year",
    "day_of_week", "is_holiday", "temperature", "marketing_spend",
    "lag_7", "lag_30", "rolling_7", "rolling_30",
]

def evaluate(name: str, y_true, y_pred) -> dict:
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100
    print(f"\n── {name} ──")
    print(f"  MAE : {mae:.2f}")
    print(f"  RMSE: {rmse:.2f}")
    print(f"  R²  : {r2:.4f}")
    print(f"  MAPE: {mape:.2f}%")
    return {"model": name, "MAE": round(mae,2), "RMSE": round(rmse,2),
            "R2": round(r2,4), "MAPE": round(mape,2)}


# ── main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    df = pd.read_csv("data/processed_sales_data.csv", parse_dates=["date"])
    df.sort_values("date", inplace=True)

    X = df[FEATURES]
    y = df["sales"]

    # chronological split (no shuffle)
    split = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split], X.iloc[split:]
    y_train, y_test = y.iloc[:split], y.iloc[split:]

    metrics_list = []

    # ── 1. Linear Regression ─────────────────────────────────────────────────
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    preds_lr = lr.predict(X_test)
    metrics_list.append(evaluate("Linear Regression", y_test, preds_lr))
    cv_lr = cross_val_score(lr, X, y, cv=5, scoring="r2")
    print(f"  CV R² (5-fold): {cv_lr.mean():.4f} ± {cv_lr.std():.4f}")
    pickle.dump(lr, open("models/linear_regression.pkl", "wb"))

    # ── 2. Random Forest ─────────────────────────────────────────────────────
    rf = RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    preds_rf = rf.predict(X_test)
    metrics_list.append(evaluate("Random Forest", y_test, preds_rf))
    cv_rf = cross_val_score(rf, X, y, cv=5, scoring="r2")
    print(f"  CV R² (5-fold): {cv_rf.mean():.4f} ± {cv_rf.std():.4f}")
    pickle.dump(rf, open("models/random_forest.pkl", "wb"))

    # feature importance
    fi = pd.DataFrame({
        "feature": FEATURES,
        "importance": rf.feature_importances_
    }).sort_values("importance", ascending=False)
    fi.to_csv("outputs/feature_importance.csv", index=False)

    # ── 3. ARIMA ─────────────────────────────────────────────────────────────
    print("\n── ARIMA (1,1,1) ──")
    try:
        train_series = df["sales"].iloc[:split]
        test_series  = df["sales"].iloc[split:]
        model_arima  = ARIMA(train_series, order=(1, 1, 1))
        fitted_arima = model_arima.fit()
        forecast     = fitted_arima.forecast(steps=len(test_series))
        metrics_list.append(evaluate("ARIMA(1,1,1)", test_series.values, forecast.values))
        fitted_arima.save("models/arima_model.pkl")
    except Exception as e:
        print(f"  ARIMA failed: {e}")

    # save predictions for visualization
    test_df = df.iloc[split:].copy()
    test_df["pred_lr"] = preds_lr
    test_df["pred_rf"] = preds_rf
    test_df.to_csv("outputs/test_predictions.csv", index=False)

    # save metrics
    with open("outputs/metrics.json", "w") as f:
        json.dump(metrics_list, f, indent=2)

    print("\n\n=== Model Comparison ===")
    print(pd.DataFrame(metrics_list).to_string(index=False))
    print("\n✅  Models saved to models/   |   Results saved to outputs/")
