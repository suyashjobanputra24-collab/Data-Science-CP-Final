# Project Implementation Report (1-Lakh Synthetic Dataset)

## 1. Project Title
**Food Delivery Time Prediction and Customer Satisfaction Risk Intelligence**

## 2. Dataset Audit & Record Counts
- **Active Raw Dataset:** `data/food_delivery_100k_raw.csv` — **`100,500` records**, `14` columns (reproducible synthetic dataset, `seed=42`). Original 5,530-row file (`data/food_delivery_prototype_raw.csv`) preserved untouched.
- **Active Cleaned Dataset:** `data/food_delivery_100k_cleaned.csv` — **`100,000` records**, `14` columns (`500` duplicate rows removed; `11,995` unrated `customer_rating`/`satisfaction` rows preserved as `NaN`; operational outliers capped at 1st/99th percentiles).
- **Train / Calibration / Test Splits:**
  - Regression (`N = 100,000`): `64,000` Train / `16,000` Conformal Calibration / `20,000` Held-out Test
  - Classification (`N = 88,005` rated): `70,404` Train / `17,601` Stratified Held-out Test (`11,995` unrated excluded)

## 3. Model Evaluation Summary (1-Lakh Held-Out Test Splits)
- **Best Regressor (`HistGradientBoosting`):** `MAE = 2.28 min`, `RMSE = 2.93 min`, $R^2 = 0.9546$, `Median AE = 1.88 min`, `MAPE = 5.51%` (vs. Linear Regression `MAE = 3.00 min`, `RMSE = 3.97 min`, $R^2 = 0.9168$).
- **Split Conformal Prediction (90% Nominal):** **`90.46%`** empirical coverage on `20,000` test orders, margin `±4.74 min` (mean width `9.47 min`).
- **Satisfaction Classification (`N = 17,601`):**
  - `Random Forest (Cost-Sensitive Balanced)`: Dissatisfied Recall **`76.11%`**, F1 `0.6102`, ROC-AUC `0.9204`
  - `Calibrated Balanced Random Forest`: Accuracy `91.86%`, Precision `68.42%`, Recall `54.87%`, Macro F1 `0.7818`, Brier `0.0600`
  - `HistGradientBoosting (Balanced)`: Dissatisfied Recall **`83.24%`**, ROC-AUC **`0.9305`**
- **Risk Queue Ranking (`N = 3,451` common test orders, base failure rate `58.6%`):** `PR-AUC = 0.9883`, `Precision@10% = 100.0%` (`1.71x` lift), `Precision@20% = 100.0%` (`1.71x` lift), `Precision@30% = 99.9%` (`1.71x` lift).
