"""
visualize.py
============
Generates publication-quality charts saved to outputs/:
  1. Raw vs cleaned sales data
  2. Actual vs predicted (LR & RF)
  3. 30-day future forecast
  4. Feature importance bar chart
  5. Model comparison (MAE / RMSE / R²)
  6. Residual distribution
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import pickle, json, warnings
warnings.filterwarnings("ignore")

from sklearn.linear_model  import LinearRegression
from sklearn.ensemble      import RandomForestRegressor

# ── style ─────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "figure.facecolor": "#0f172a",
    "axes.facecolor":   "#1e293b",
    "axes.edgecolor":   "#334155",
    "axes.labelcolor":  "#cbd5e1",
    "xtick.color":      "#94a3b8",
    "ytick.color":      "#94a3b8",
    "text.color":       "#f1f5f9",
    "grid.color":       "#334155",
    "grid.linestyle":   "--",
    "grid.alpha":       0.5,
    "legend.facecolor": "#1e293b",
    "legend.edgecolor": "#334155",
    "font.size":        10,
})
PALETTE = ["#38bdf8", "#f472b6", "#34d399", "#fb923c", "#a78bfa"]

# ── load data ─────────────────────────────────────────────────────────────────
raw  = pd.read_csv("data/raw_sales_data.csv",       parse_dates=["date"])
proc = pd.read_csv("data/processed_sales_data.csv", parse_dates=["date"])
preds= pd.read_csv("outputs/test_predictions.csv",  parse_dates=["date"])
fi   = pd.read_csv("outputs/feature_importance.csv")
with open("outputs/metrics.json") as f:
    metrics = json.load(f)

rf = pickle.load(open("models/random_forest.pkl", "rb"))
lr = pickle.load(open("models/linear_regression.pkl", "rb"))

FEATURES = [
    "day_of_year", "week_of_year", "month", "quarter", "year",
    "day_of_week", "is_holiday", "temperature", "marketing_spend",
    "lag_7", "lag_30", "rolling_7", "rolling_30",
]


# ══════════════════════════════════════════════════════════════════════════════
# CHART 1 – Raw vs Cleaned
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=False)
fig.suptitle("1 · Raw vs Cleaned Sales Data", fontsize=14, fontweight="bold",
             color="#f1f5f9", y=1.01)

axes[0].plot(raw["date"], raw["sales"], color=PALETTE[0], lw=0.8, alpha=0.8)
axes[0].set_title("Raw Data (with missing values & outliers)", color="#94a3b8")
axes[0].set_ylabel("Sales ($)")
axes[0].grid(True)

axes[1].plot(proc["date"], proc["sales"], color=PALETTE[2], lw=0.8)
axes[1].set_title("Cleaned & Preprocessed Data", color="#94a3b8")
axes[1].set_ylabel("Sales ($)")
axes[1].set_xlabel("Date")
axes[1].grid(True)

plt.tight_layout()
plt.savefig("outputs/01_raw_vs_cleaned.png", dpi=150, bbox_inches="tight",
            facecolor="#0f172a")
plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# CHART 2 – Actual vs Predicted
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
fig.suptitle("2 · Actual vs Predicted Sales", fontsize=14, fontweight="bold",
             color="#f1f5f9")

for ax, col, name, color in [
    (axes[0], "pred_lr", "Linear Regression", PALETTE[1]),
    (axes[1], "pred_rf", "Random Forest",     PALETTE[0]),
]:
    ax.plot(preds["date"], preds["sales"], color="#94a3b8", lw=1.2,
            label="Actual", alpha=0.8)
    ax.plot(preds["date"], preds[col],     color=color,    lw=1.2,
            label=f"Predicted ({name})", linestyle="--")
    ax.fill_between(preds["date"], preds["sales"], preds[col],
                    alpha=0.12, color=color)
    ax.set_title(name, color="#94a3b8")
    ax.set_ylabel("Sales ($)")
    ax.legend(fontsize=9)
    ax.grid(True)

axes[1].set_xlabel("Date")
plt.tight_layout()
plt.savefig("outputs/02_actual_vs_predicted.png", dpi=150, bbox_inches="tight",
            facecolor="#0f172a")
plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# CHART 3 – 30-Day Future Forecast
# ══════════════════════════════════════════════════════════════════════════════
last = proc.iloc[-1]
future_dates = pd.date_range(start=proc["date"].iloc[-1] + pd.Timedelta("1D"),
                              periods=30, freq="D")

future_rows = []
for i, d in enumerate(future_dates):
    row = {
        "date": d,
        "day_of_year":  d.dayofyear,
        "week_of_year": d.isocalendar()[1],
        "month":        d.month,
        "quarter":      (d.month - 1) // 3 + 1,
        "year":         d.year,
        "day_of_week":  d.dayofweek,
        "is_holiday":   0,
        "temperature":  float(proc["temperature"].mean()),
        "marketing_spend": float(proc["marketing_spend"].mean()),
        "lag_7":   float(proc["sales"].iloc[-(7  - i % 7)]),
        "lag_30":  float(proc["sales"].iloc[-(30 - i % 30)]),
        "rolling_7":  float(proc["sales"].iloc[-7:].mean()),
        "rolling_30": float(proc["sales"].iloc[-30:].mean()),
    }
    future_rows.append(row)

future_df = pd.DataFrame(future_rows)
future_df["forecast_rf"] = rf.predict(future_df[FEATURES])
future_df["forecast_lr"] = lr.predict(future_df[FEATURES])
future_df.to_csv("outputs/future_forecast.csv", index=False)

fig, ax = plt.subplots(figsize=(14, 6))
fig.suptitle("3 · 30-Day Future Sales Forecast", fontsize=14,
             fontweight="bold", color="#f1f5f9")

hist = proc.tail(60)
ax.plot(hist["date"],         hist["sales"],           color="#94a3b8", lw=1.2,
        label="Historical (last 60 days)")
ax.plot(future_df["date"],    future_df["forecast_rf"], color=PALETTE[0], lw=2,
        label="RF Forecast",  marker="o", ms=4)
ax.plot(future_df["date"],    future_df["forecast_lr"], color=PALETTE[1], lw=2,
        label="LR Forecast",  linestyle="--")
ax.axvline(proc["date"].iloc[-1], color="#fb923c", lw=1.5, linestyle=":",
           label="Forecast Start")
ax.fill_between(future_df["date"],
                future_df["forecast_rf"] * 0.92,
                future_df["forecast_rf"] * 1.08,
                alpha=0.15, color=PALETTE[0], label="RF Confidence (±8%)")
ax.set_xlabel("Date");  ax.set_ylabel("Sales ($)")
ax.legend(fontsize=9);  ax.grid(True)
plt.tight_layout()
plt.savefig("outputs/03_future_forecast.png", dpi=150, bbox_inches="tight",
            facecolor="#0f172a")
plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# CHART 4 – Feature Importance
# ══════════════════════════════════════════════════════════════════════════════
fig, ax = plt.subplots(figsize=(10, 7))
fig.suptitle("4 · Feature Importance (Random Forest)", fontsize=14,
             fontweight="bold", color="#f1f5f9")

colors = [PALETTE[i % len(PALETTE)] for i in range(len(fi))]
bars = ax.barh(fi["feature"], fi["importance"], color=colors, edgecolor="none")
for bar, val in zip(bars, fi["importance"]):
    ax.text(bar.get_width() + 0.002, bar.get_y() + bar.get_height() / 2,
            f"{val:.3f}", va="center", fontsize=8, color="#94a3b8")
ax.set_xlabel("Importance Score");  ax.grid(True, axis="x")
ax.invert_yaxis()
plt.tight_layout()
plt.savefig("outputs/04_feature_importance.png", dpi=150, bbox_inches="tight",
            facecolor="#0f172a")
plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# CHART 5 – Model Comparison
# ══════════════════════════════════════════════════════════════════════════════
met_df = pd.DataFrame(metrics)
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle("5 · Model Comparison", fontsize=14, fontweight="bold", color="#f1f5f9")

for ax, col, title, color in [
    (axes[0], "MAE",  "Mean Absolute Error  ↓",  PALETTE[1]),
    (axes[1], "RMSE", "Root Mean Sq. Error  ↓",  PALETTE[0]),
    (axes[2], "R2",   "R² Score              ↑",  PALETTE[2]),
]:
    bars = ax.bar(met_df["model"], met_df[col], color=color, width=0.5,
                  edgecolor="none")
    for bar, val in zip(bars, met_df[col]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                f"{val:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_title(title, color="#94a3b8", fontsize=10)
    ax.set_xticks(range(len(met_df)))
    ax.set_xticklabels(met_df["model"], rotation=15, ha="right", fontsize=8)
    ax.grid(True, axis="y")

plt.tight_layout()
plt.savefig("outputs/05_model_comparison.png", dpi=150, bbox_inches="tight",
            facecolor="#0f172a")
plt.close()


# ══════════════════════════════════════════════════════════════════════════════
# CHART 6 – Residual Distribution
# ══════════════════════════════════════════════════════════════════════════════
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("6 · Residual Distribution", fontsize=14, fontweight="bold",
             color="#f1f5f9")

for ax, col, name, color in [
    (axes[0], "pred_lr", "Linear Regression", PALETTE[1]),
    (axes[1], "pred_rf", "Random Forest",     PALETTE[0]),
]:
    residuals = preds["sales"] - preds[col]
    ax.hist(residuals, bins=30, color=color, alpha=0.7, edgecolor="none")
    ax.axvline(0, color="#fb923c", lw=1.5, linestyle="--")
    ax.set_title(name, color="#94a3b8")
    ax.set_xlabel("Residual (Actual − Predicted)")
    ax.set_ylabel("Frequency")
    ax.grid(True)

plt.tight_layout()
plt.savefig("outputs/06_residuals.png", dpi=150, bbox_inches="tight",
            facecolor="#0f172a")
plt.close()

print("✅  All 6 charts saved to outputs/")
