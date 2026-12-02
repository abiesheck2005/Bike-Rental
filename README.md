**Bike Sharing Demand Prediction**

A machine learning project that analyzes historical hourly bike-sharing usage data from the Capital Bikeshare system (2011–2012) to uncover key demand drivers and predict hourly rental bike counts (`cnt`).

---

**Project Overview**

Bike-sharing systems generate vast amounts of temporal and environmental data. By understanding how weather conditions, seasonal changes, and daily commuter cycles impact ridership, operators can optimize bike distribution and fleet management. 

In this project, we perform end-to-end **Exploratory Data Analysis (EDA)**, **Feature Engineering**, **Outlier Treatment**, and **Regression Modeling**—comparing linear models against tree-based ensembles to achieve an **$R^2$ score of 0.948** using **XGBoost**.

---
**Dataset Summary**

The dataset (`hour.csv`) contains **17,379 hourly records** and **17 features** spanning two years (2011–2012), with zero missing or duplicate values.

- **Temporal Features:** `dteday` (date), `season` (spring, summer, fall, winter), `yr` (2011/2012), `mnth` (1–12), `hr` (0–23), `holiday`, `weekday`, `workingday`
- **Weather Features:** `weathersit` (Clear, Mist, Light Snow, Heavy Rain), `temp` (normalized temperature), `atemp` (feels-like temperature), `hum` (humidity), `windspeed`
- **Target & User Breakdown:** `casual` (non-registered users), `registered` (members), `cnt` (total hourly bike rentals — **Target Variable**)

---
**Key Exploratory Insights**

- **Bimodal Commuter Peaks:** Hourly demand spikes sharply at **8:00 AM** and **5:00 PM – 6:00 PM**, driven heavily by weekday office commuters.
- **Seasonal & Weather Impact:** **Fall** and **Summer** record the highest average rentals, while **Spring** sees the lowest. Clear, warm weather boosts ridership, whereas high humidity (>0.7), heavy rain, and strong winds reduce demand.
- **Year-over-Year Growth:** Average hourly rentals increased substantially from 2011 to 2012, reflecting growing adoption of the bike-sharing network.
- **Multicollinearity:** `temp` and `atemp` showed a 0.99 correlation; `temp` was dropped during preprocessing to prevent redundancy.

---**
 Data Preprocessing & Feature Engineering**

1. **Date Extraction:** Extracted `day` from `dteday` and dropped `instant` and raw `dteday`.
2. **Outlier Capping:** Applied the **IQR method** to cap extreme upper values in `windspeed` (> 0.4775).
3. **Categorical Encoding:** One-hot encoded `season`, `month`, `weekday`, and `weathersit` (`drop_first=True`).
4. **Target Leakage Prevention:** Removed `casual` and `registered` counts since their sum equals the target variable `cnt`.
5. **Feature Scaling:** Applied `MinMaxScaler` to numerical features (`atemp`, `humidity`, `windspeed`) and saved the scaler (`scaler.pkl`) for inference.
6. **Train-Test Split:** Split data into **80% training (13,903 rows)** and **20% testing (3,476 rows)** (`random_state=32`).

---

Model 

Five regression algorithms were trained and evaluated on the test set using **MSE**, **MAE**, and **$R^2$ Score**:

| Model | Test MSE | Test MAE | Test $R^2$ Score |
| :--- | :---: | :---: | :---: |
| **Linear Regression** | 19,543.49 | 104.46 | 0.399 |
| **Ridge Regression** | 19,543.84 | 104.46 | 0.399 |
| **Decision Tree (Tuned via GridSearchCV)** | 4,301.10 | 41.68 | 0.868 |
| **Random Forest Regressor** | 1,910.38 | 26.60 | 0.941 |
| **XGBoost Regressor (Best Model)** | **1,664.54** | **26.04** | **0.948** |

> **Why XGBoost Won:** Linear models struggled to capture non-linear hourly and seasonal interactions ($R^2 \approx 0.40$). Tree-based ensembles handled these complex interactions effectively, with **XGBoost** achieving the lowest error (~26 bikes/hour MAE).

---
