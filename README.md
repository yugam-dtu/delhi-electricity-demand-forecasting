# Predictive Analysis of Delhi Electricity Demand Using Supervised Machine Learning

This repository contains the complete implementation and project files for the **Predictive Analysis of Delhi Electricity Demand** project. The project was developed as part of the course **CS106: Basics of Machine Learning & Applications** at the Department of Computer Science & Engineering, **Delhi Technological University (DTU)**.

---

## 📌 Project Overview

Electricity demand prediction is a critical problem for modern smart cities like Delhi. Population growth, extreme seasonal weather variations (intense summers and cold winters), and daily consumption cycles lead to highly volatile electricity usage. Accurate forecasting of electricity demand prevents:
* **Over-procurement:** Wasting public funds on purchasing surplus power.
* **Under-procurement:** Forced load shedding and blackouts during peak hours.

This project implements a complete, end-to-end supervised machine learning pipeline that preprocesses weather/grid data, engineers 32 custom features (lags, rolling stats, cyclical time transforms), trains multiple regression models, and outputs accurate short-term demand forecasts.

---

## 🛠️ Repository Structure

```
delhi-electricity-demand/
├── data/
│   └── delhi_electricity_demand.csv    # Dataset (262,944 records, 19 raw columns)
├── plots/
│   ├── fig1_eda_demand_profile.png     # EDA: Demand Distribution & Daily Profile
│   ├── fig2_eda_seasonal_patterns.png   # EDA: Monthly Peaks & Day of Week trends
│   └── fig3_feature_importance.png     # LightGBM Feature Importances
├── src/
│   ├── __init__.py
│   ├── generate_mock_data.py           # Generates 15-year synthetic dataset
│   ├── data_preprocessing.py           # Preprocesses columns and handles sequential split
│   ├── feature_engineering.py          # Extracts all 32 final model features
│   ├── eda.py                          # Plots and saves EDA figures
│   └── model_training.py               # Model fitting, evaluation, and serialization
├── models/
│   ├── best_lightgbm_model.joblib      # Saved model checkpoint (Best performer)
│   └── model_metrics_comparison.csv    # Evaluated test metrics for all models
├── requirements.txt                    # List of required packages
├── report.tex                          # Original LaTeX Report Source
├── REPORT.md                           # Markdown version of the academic report
├── main.py                             # Orchestrator script to run the entire pipeline
└── README.md                           # Project homepage documentation
```

---

## 📊 Dataset & Feature Engineering

The pipeline processes a dataset containing half-hourly records (48 periods per day) spanning 15 years (~262,944 rows).

The final model utilizes **32 features**, including:
1. **Datetime Extractors:** Year, Month, Day, DayofWeek, Quarter, isWeekend.
2. **Cyclical Encodings:** Sine and Cosine transformations for Month and Period (half-hour block) to capture the continuity of time (e.g., block 48 is adjacent to block 1).
   * $\text{Period\_sin} = \sin\left(\frac{2\pi \cdot \text{Period}}{48}\right)$, $\text{Period\_cos} = \cos\left(\frac{2\pi \cdot \text{Period}}{48}\right)$
3. **Lag Features:** `Demand_Lag1` (previous block), `Demand_Lag48` (same time yesterday), and `Demand_Lag336` (same time last week) to leverage recent temporal dependencies.
4. **Rolling Statistics:** `Demand_Roll24_mean` (12-hour average), `Demand_Roll48_mean` (24-hour average), and `Demand_Roll48_std` (24-hour volatility).
   * *Note: All rolling features are shifted by 1 period before calculations to prevent future target leakage.*

---

## 🚀 Getting Started

### Prerequisites

* Python 3.8+
* Git

### Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/YUGAM-DTU/delhi-electricity-demand.git
   cd delhi-electricity-demand
   ```

2. **Create and activate a virtual environment:**
   ```bash
   python -m venv venv
   # On Windows:
   venv\Scripts\activate
   # On macOS/Linux:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

### Running the Pipeline

To run the complete pipeline (mock data generation, preprocessing, feature engineering, plot generation, and model training):
```bash
python main.py
```

This will:
1. Create a synthetic dataset at `data/delhi_electricity_demand.csv` if it does not already exist.
2. Clean the columns, label encode categorical columns, and calculate all engineered features.
3. Split the data chronologically (70% Train, 15% Val, 15% Test) to ensure no data leakage.
4. Generate and save EDA plots to `plots/`.
5. Train **Linear Regression (Ridge)**, **Random Forest**, **XGBoost**, **LightGBM**, and **CatBoost**.
6. Output a summary performance table and serialize the best LightGBM model to `models/`.

---

## 📈 Model Performance & Results

### 1. Original Dataset Results (from Academic Report)
These are the evaluation metrics reported in the original project report on the held-out test set:

| Model | MAE (MW) | RMSE (MW) | MAPE |
| :--- | :---: | :---: | :---: |
| **LightGBM** | **218.18** | **290.31** | **0.248** |
| XGBoost | 305.32 | 315.85 | 0.293 |
| CatBoost | 320.51 | 334.56 | 0.358 |
| Linear Regression | 578.94 | 478.47 | 0.580 |

### 2. Local Pipeline Results (on Generated Mock Dataset)
These are the actual metrics achieved by running the local pipeline orchestrator (`python main.py`) using the synthetic 15-year dataset:

| Model | Val MAE | Val RMSE | Val MAPE | Test MAE | Test RMSE | Test MAPE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM** | **117.72** | **153.46** | **0.0653** | **116.19** | **151.91** | **0.0666** |
| XGBoost | 125.17 | 163.61 | 0.0693 | 123.15 | 161.22 | 0.0704 |
| Random Forest | 126.82 | 168.62 | 0.0698 | 123.77 | 164.55 | 0.0704 |
| CatBoost | 127.14 | 165.56 | 0.0707 | 125.51 | 163.52 | 0.0720 |
| Linear Regression | 172.32 | 224.15 | 0.0962 | 166.57 | 217.21 | 0.0964 |

### Key Findings
1. **LightGBM** consistently emerges as the best-performing model across both datasets, achieving the lowest MAE and MAPE.
2. **Lag Features** (specifically `Demand_Lag336` representing last week's demand and `Demand_Lag48` representing yesterday's demand) carry the highest predictive importance in the tree-based models.
3. **Temporal and Seasonal Variables** (such as weather conditions and cyclical month transformations) are correctly prioritized by the models, aligning with real-world energy consumption peaks during summers and winters.


---

## 👥 Authors
* **Vinay Kumar Goyal** (Roll Number: 25/A06/057)
* **Vikesh** (Roll Number: 25/A06/056)
* **Yugam** (Roll Number: 25/A06/072)

**Delhi Technological University (DTU)**
