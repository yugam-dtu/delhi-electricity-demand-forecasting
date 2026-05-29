# Predictive Analysis of Delhi Electricity Demand Using Supervised Machine Learning

**Department of Computer Science & Engineering**  
**Delhi Technological University**  
*(Formerly Delhi College of Engineering)*  
*Shahbad Daulatpur, Main Bawana Road, Delhi-110042*  

**CS106: Basics of Machine Learning & Applications**  

### Submitted by:
| Name | Roll Number |
| :--- | :--- |
| Vinay Kumar Goyal | 25/A06/057 |
| Vikesh | 25/A06/056 |
| Yugam | 25/A06/072 |

**Semester:** 2 | **Academic Year:** 2025–26

---

## Abstract
* **Electricity demand prediction** is an important problem in modern cities like Delhi, where population density, industrial activity, and seasonal variations lead to highly fluctuating power consumption. Accurate forecasting of electricity demand helps power distribution companies manage resources efficiently, reduce power outages, and optimize electricity generation and distribution.
* This project focuses on building a system that can predict electricity demand in Delhi using historical data and modern machine learning techniques. The system aims to analyze past consumption patterns along with external factors such as weather, time, and seasonal trends to make accurate future predictions.
* The goal of this project is to design a scalable, reliable, and easy-to-use prediction system that can assist in decision-making for electricity providers as well as policymakers.

---

## 1. Introduction
Electricity is one of the most essential resources for a modern city like Delhi, supporting residential, commercial, and industrial activities. The demand for electricity in Delhi varies significantly due to factors such as weather conditions, population growth, and daily usage patterns. During extreme seasons like summer and winter, electricity consumption increases sharply because of the higher use of cooling and heating appliances. Therefore, accurate prediction of electricity demand becomes very important for effective planning and management of power generation and distribution.

Traditional forecasting methods often struggle to capture complex patterns and sudden changes in demand. With advancements in technology, machine learning and data-driven approaches provide better solutions for predicting electricity usage. This project focuses on analyzing historical electricity consumption data along with external factors such as temperature and time to understand usage patterns. Based on this analysis, a predictive model is developed to estimate future electricity demand. The system aims to reduce power shortages, improve efficiency in electricity distribution, and support better decision-making for electricity providers and government authorities. Overall, this project shows how data science can be used to solve real-world energy management problems in an efficient and practical way.

### 1.1 Problem Statement
Despite significant infrastructure investment, grid stability remains a challenge. The administration has identified that recent power outages were not caused by a shortage of electricity, but by inaccurate demand forecasting.

The Chief Minister has expressed dissatisfaction with current estimation methods, noting that they result in either:
* **Over-procurement:** Wasting public funds on surplus electricity.
* **Under-procurement:** Leading to forced load shedding and blackouts during peak hours.

### 1.2 Objectives
* Analyze historical electricity consumption data across different time periods and seasons.
* Engineer meaningful features such as temperature, time of day, day type (weekday/weekend), and seasonal indicators that influence electricity consumption.
* Build and compare multiple prediction models including Linear Regression, Random Forest, LightGBM, and XGBoost to forecast electricity demand.
* Handle data inconsistencies and missing values using proper preprocessing techniques to ensure reliable model performance.
* Evaluate models using performance metrics such as Mean Absolute Error (MAE), Mean Squared Error (MSE), Root Mean Squared Error (RMSE), and cross-validation.

---

## 2. Methodology

### 2.1 Dataset Description
The Delhi Electricity Demand dataset contains 262,944 records and 19 features, partly synthetically generated to reflect real-world Delhi electricity consumption trends. The target variable is `Delhi_Demand` (continuous). The raw columns include identifiers, date, weather conditions, holiday indicators, solar/wind generation capacities, and power grid supplies from neighboring states.

### 2.2 Feature Engineering
Table 2 lists all 32 features used in the final model (including engineered variables):

#### Table 2: Selected Features with Type and Description (\* denotes engineered features)

| Feature | Type | Description |
| :--- | :--- | :--- |
| **Period** | Numeric | Period of the demand (e.g., 30-min block) |
| **Weather_Description** | Categorical | Description of weather (e.g., sunny, rainy) |
| **Holiday_Flag** | Numeric | Either Holiday (1) or not (0) |
| **Solar_Gen** | Numeric | Amount of solar generation power |
| **Solar_Cap** | Numeric | Capacity to generate solar power |
| **Wind_Gen** | Numeric | Amount of wind generation power |
| **Wind_Cap** | Numeric | Capacity to generate wind power |
| **Power_Rajasthan** | Numeric | Power supply from Rajasthan |
| **Power_Gujarat** | Categorical | Power supply from Gujarat |
| **Power_Punjab** | Numeric | Power supply from Punjab |
| **Power_Haryana** | Numeric | Power supply from Haryana |
| **Power_UP** | Numeric | Power supply from UP |
| **Power_Maharashtra** | Numeric | Power supply from Maharashtra |
| **Grid_Status** | Categorical | Status of Grid |
| **Grid_Reserve** | Numeric | Power in reserve in the grid |
| **Pump_Power** | Numeric | Power of the pump |
| **Year\*** | Engineered | Derived from Date |
| **Month\*** | Engineered | Derived from Date |
| **Day\*** | Engineered | Derived from Date |
| **DayofWeek\*** | Engineered | Derived from Date (0-6) |
| **isWeekend\*** | Engineered | Derived from Date (0 or 1) |
| **Quarter\*** | Engineered | Derived from Date |
| **Period_sin\*** | Engineered | Sine transformation of Period |
| **Period_cos\*** | Engineered | Cosine transformation of Period |
| **Month_sin\*** | Engineered | Sine transformation of Month |
| **Month_cos\*** | Engineered | Cosine transformation of Month |
| **Demand_Lag1\*** | Engineered | Demand at t-1 (previous block) |
| **Demand_Lag48\*** | Engineered | Demand at t-48 (previous day same time) |
| **Demand_Lag336\*** | Engineered | Demand at t-336 (previous week same time) |
| **Demand_Roll24_mean\*** | Engineered | Moving average over 24 periods (12 hours) |
| **Demand_Roll48_mean\*** | Engineered | Moving average over 48 periods (24 hours) |
| **Demand_Roll48_std\*** | Engineered | Moving standard deviation over 48 periods |

### 2.3 Preprocessing Pipeline
To prevent data leakage, the preprocessing follows a strict order:
1. **Label Encoding:** Categorical variables (`Weather_Description` and `Grid_Status`) are encoded using `LabelEncoder` fitted on the full dataset before splitting.
2. **Sequential Data Split:** The dataset is split sequentially (e.g., chronological split: train 70%, val 15%, test 15%) because time-series cross-validation requires preserving temporal order.
3. **Feature Engineering:** Features listed in Table 2 are computed within the splits.
4. **Exploratory Data Analysis (EDA):** Performed to visualize trends and distributions.

---

## 3. Model Selection
Four supervised regression algorithms were selected:
1. **Linear Regression:** L2 regularized (Ridge) baseline model ($C=1.0$).
2. **Random Forest:** Ensemble of 300 decision trees (`max_depth=15`) to capture non-linearities.
3. **XGBoost:** Gradient boosted trees (`n_estimators=200`, `learning_rate=0.05`, `max_depth=5`).
4. **LightGBM:** Light Gradient Boosting Machine. It uses leaf-wise tree growth, achieving high efficiency on large tabular datasets.

### 3.1 Evaluation Metrics
The models are evaluated using:
* **MAE (Mean Absolute Error):**  
  $$\text{MAE} = \frac{1}{n}\sum_{i=1}^{n}|y_i - \hat{y}_i|$$
* **RMSE (Root Mean Squared Error):**  
  $$\text{RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i - \hat{y}_i)^2}$$
* **MAPE (Mean Absolute Percentage Error):**  
  $$\text{MAPE} = \frac{1}{n}\sum_{i=1}^{n}\left|\frac{y_i - \hat{y}_i}{y_i}\right|$$

---

## 4. Results

### 4.1 Model Performance Comparison
Table 1 presents the performance metrics of the models on the held-out test set:

#### Table 1: Model Performance on Test Set
| Model | MAE | RMSE | MAPE |
| :--- | :---: | :---: | :---: |
| **LightGBM** | **218.18** | **290.31** | **0.248** |
| XGBoost | 305.32 | 315.85 | 0.293 |
| CatBoost | 320.51 | 334.56 | 0.358 |
| Linear Regression | 578.94 | 478.47 | 0.58 |

LightGBM achieved the best performance with **MAE = 218.18**, **RMSE = 290.31**, and **MAPE = 0.248**. Other boosting models showed signs of minor overfitting, while Linear Regression was insufficient to model the non-linear dependencies.

### 4.2 Feature Importance
* **Lag Features:** Engineered features like `Demand_Lag1`, `Demand_Lag48`, and `Demand_Lag336` had the highest importance.
* **Temporal and Seasonal Variables:** Date-time values and `Weather_Description` had the second highest importance, representing seasonal variation (high summer demand vs. low winter demand).
* **Holiday Flag:** Assigned the least importance, indicating that power demand is negligibly dependent on whether a day is a holiday.

---

## 5. Conclusion
* **LightGBM** is the most suitable model for Delhi's electricity demand prediction, achieving the best metrics.
* Feature engineering, specifically lags and rolling averages, significantly increased model predictive accuracy.
* Time-series data splitting was crucial in preventing data leakage and ensuring the reliability of evaluation.

### Future Scope
* Hyperparameter tuning using Bayesian Optimization or Grid Search.
* Deployment as a cloud API (AWS/GCP) to support real-time predictions.
* Creating interactive dashboards (React/Power BI) for grid operator visualization.
