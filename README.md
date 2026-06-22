# 📈 Predictive Analytics Using Historical Data

> **Internship Project** | Regression & Time-Series Forecasting  
> Forecast future sales trends using machine learning and statistical models.

---

## 🎯 Project Overview

This project implements a complete **predictive analytics pipeline** that:

- **Generates** a realistic synthetic historical sales dataset (2 years of daily data)  
- **Preprocesses** raw data — handles missing values, removes outliers, engineers features  
- **Trains** three models: Linear Regression, Random Forest, and ARIMA  
- **Evaluates** each model with MAE, RMSE, R², and MAPE  
- **Forecasts** the next 30 days of sales  
- **Visualises** every stage with publication-quality charts  

---

## 🗂️ Project Structure

```
predictive_analytics/
│
├── data/                       # Raw & processed datasets (auto-generated)
│   ├── raw_sales_data.csv
│   └── processed_sales_data.csv
│
├── models/                     # Saved trained models
│   ├── linear_regression.pkl
│   ├── random_forest.pkl
│   └── arima_model.pkl
│
├── outputs/                    # Charts & result files
│   ├── 01_raw_vs_cleaned.png
│   ├── 02_actual_vs_predicted.png
│   ├── 03_future_forecast.png
│   ├── 04_feature_importance.png
│   ├── 05_model_comparison.png
│   ├── 06_residuals.png
│   ├── feature_importance.csv
│   ├── test_predictions.csv
│   ├── future_forecast.csv
│   └── metrics.json
│
├── data_preprocessing.py       # Data generation & preprocessing
├── train_models.py             # Model training & evaluation
├── visualize.py                # Chart generation
├── main.py                     # One-command pipeline runner
├── requirements.txt
└── README.md
```

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/YOUR_USERNAME/predictive-analytics.git
cd predictive-analytics
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the full pipeline
```bash
python main.py
```

Or run each step individually:
```bash
python data_preprocessing.py   # Step 1 – Generate & clean data
python train_models.py          # Step 2 – Train & evaluate models
python visualize.py             # Step 3 – Create all charts
```

---

## 📊 Models Used

| Model | Type | Best For |
|---|---|---|
| **Linear Regression** | Regression | Baseline, interpretable |
| **Random Forest** | Ensemble | Non-linear patterns, feature importance |
| **ARIMA(1,1,1)** | Time-Series | Autocorrelated sequential data |

---

## 📐 Evaluation Metrics

| Metric | Description |
|---|---|
| **MAE** | Mean Absolute Error — average prediction error |
| **RMSE** | Root Mean Squared Error — penalises large errors |
| **R²** | Coefficient of Determination — variance explained |
| **MAPE** | Mean Absolute Percentage Error |

---

## 🖼️ Outputs

The pipeline produces 6 charts automatically:

1. **Raw vs Cleaned** — effect of preprocessing  
2. **Actual vs Predicted** — both models on test set  
3. **30-Day Forecast** — future trend with confidence band  
4. **Feature Importance** — which features drive predictions  
5. **Model Comparison** — MAE / RMSE / R² side by side  
6. **Residual Distribution** — error analysis  

---

## 🧠 Key Concepts Demonstrated

- ✅ Time-series data generation with trend, seasonality, and noise  
- ✅ Missing value imputation (linear interpolation)  
- ✅ Outlier removal using IQR method  
- ✅ Feature engineering (lag features, rolling averages, date parts)  
- ✅ Feature scaling with MinMaxScaler  
- ✅ Chronological train/test split (no data leakage)  
- ✅ 5-fold cross-validation  
- ✅ ARIMA time-series forecasting  
- ✅ Future forecasting with confidence intervals  

---

## 🛠️ Tech Stack

- **Python 3.10+**  
- **pandas** — data manipulation  
- **scikit-learn** — ML models & metrics  
- **statsmodels** — ARIMA  
- **matplotlib / seaborn** — visualisation  
- **numpy** — numerical computing  

---

## 👤 Author

**Your Name**  
Internship Project — Predictive Analytics  
*[Add your college / organisation name here]*

---

## 📄 License

This project is open-source under the [MIT License](LICENSE).
