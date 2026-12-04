# Project Implementation Report (98,417 Cleaned Synthetic Records)

## 1. Project Title
**Food Delivery Time Prediction and Customer Satisfaction Risk Intelligence**

## 2. Dataset Audit & Record Counts
- **Active Raw Dataset:** `data/food_delivery_orders_raw.csv` — **`98,880` records**, `14` columns (reproducible synthetic dataset, `seed=42`). Original 5,530-row file (`data/food_delivery_prototype_raw.csv`) preserved untouched.
- **Active Cleaned Dataset:** `data/food_delivery_orders_cleaned.csv` — **`98,417` records**, `14` columns (`463` duplicate rows removed; `11,780` unrated `customer_rating`/`satisfaction` rows preserved as `NaN`; operational outliers capped at 1st/99th percentiles).
- **Train / Calibration / Test Splits:**
  - Regression (`N = 98,417`): `62,986` Train / `15,747` Conformal Calibration / `19,684` Held-out Test
  - Classification (`N = 86,637` rated): `69,309` Train / `17,328` Stratified Held-out Test (`11,780` unrated excluded)

## 3. Model Evaluation Summary (Held-Out Test Splits)
- **Best Regressor (`HistGradientBoosting`):** `MAE = 2.30 min`, `RMSE = 2.97 min`, $R^2 = 0.9529$, `Median AE = 1.91 min`, `MAPE = 5.54%` (vs. Linear Regression `MAE = 3.02 min`, `RMSE = 3.98 min`, $R^2 = 0.9156$).
- **Split Conformal Prediction (90% Nominal):** **`90.12%`** empirical coverage on `19,684` test orders, margin `±4.72 min` (mean width `9.44 min`).
- **Satisfaction Classification (`N = 17,328`):**
  - `Calibrated Balanced Random Forest`: Accuracy `92.34%`, Precision `71.09%`, Recall `57.10%`, F1 `0.6333`, Macro F1 `0.7953`, ROC-AUC `0.9257`, Brier `0.0572`
  - `Random Forest (Cost-Sensitive Balanced)`: Dissatisfied Recall **`77.68%`**, F1 `0.6117`, ROC-AUC `0.9255`
  - `HistGradientBoosting (Balanced)`: Dissatisfied Recall **`84.35%`**, ROC-AUC **`0.9336`**
- **Risk Queue Ranking (`N = 3,501` common test orders, base failure rate `57.9%`):** `PR-AUC = 0.9864`, `Precision@10% = 100.0%` (`1.73x` lift), `Precision@20% = 100.0%` (`1.73x` lift), `Precision@30% = 100.0%` (`1.73x` lift).
