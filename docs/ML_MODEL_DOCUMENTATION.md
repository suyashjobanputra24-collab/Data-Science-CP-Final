# FoodOps AI — ML & AI Model Documentation

All metrics below were empirically measured during execution on the canonical 5,500-record dataset (`seed=42`) with strict zero-leakage train/calibration/test splits.

## 1. Delivery Time Prediction & Split Conformal Prediction
- **Features (Pre-Dispatch Only):** `distance_km`, `preparation_time_min`, `hour`, `number_of_items`, `order_value`, `estimated_delivery_min`, `restaurant_rating`, `courier_rating`, `traffic`, `weather`.
- **Splits:** Train = `3,520`, Calibration = `880`, Held-out Test = `1,100`.
- **Selected Model (`HistGradientBoostingRegressor`):**
  - **MAE:** `2.59 min` | **RMSE:** `3.32 min` | **$R^2$:** `0.9406` | **MAPE:** `6.08%`
  - Outperforms Multiple Linear Regression baseline (`MAE = 2.98 min`, `RMSE = 3.89 min`, $R^2 = 0.9181$).
- **Split Conformal Prediction (Nominal 90% Target):**
  - **Empirical Coverage:** `89.45%` (gap `-0.55%`)
  - **Conformal Margin ($q_{0.90}$):** `±5.20 min` (mean interval width `10.41 min`).

## 2. Customer Satisfaction Risk Classification
- **Excluded Post-Order Targets:** `actual_delivery_min`, `customer_rating` (661 unrated records preserved as `NaN`).
- **Splits:** Train = `3,871`, Held-out Test = `968` (Stratified, `11.3%` dissatisfied minority).
- **Benchmark Results:**
  - `HistGradientBoosting (Balanced)`: Accuracy `90.60%`, Dissatisfied Recall **`65.14%`**, F1 `0.6094`, Macro F1 `0.7780`, ROC-AUC `0.8967`.
  - `Calibrated Balanced Random Forest`: Accuracy `91.94%`, Dissatisfied Precision `70.67%`, Recall `48.62%`, ROC-AUC `0.9068`, Brier Score `0.0622`.
  - Baseline Default Random Forest had only `36.70%` minority recall.

## 3. Risk Intelligence Audit Fix & Ranking Validation
### Root Cause Found During Audit
In the baseline `src/risk_intelligence.py`, `batch_assess()` sorted rows descending by `priority_risk_score`, after which `evaluate_prioritization_queue()` assigned unsorted `.values` arrays for `actual_delivery_min` and `satisfaction`. This scrambled ground-truth labels and produced artificial `~0.94x` lift.

### Verified Results After Index-Alignment Fix ($N=180$ common test orders, base failure rate `62.22%`)
- **Top 10% Queue:** Precision@10% = **`100.0%`** (`18/18`), Recall@10% = `16.07%`, **Lift = `1.61x`**
- **Top 20% Queue:** Precision@20% = **`100.0%`** (`36/36`), Recall@20% = `32.14%`, **Lift = `1.61x`**
- **Top 30% Queue:** Precision@30% = **`100.0%`** (`54/54`), Recall@30% = `48.21%`, **Lift = `1.61x`**
- **PR-AUC (Failure):** **`0.9894`** | **ROC-AUC (Failure):** **`0.9837`**
- **Calibration Brier Scores:** Delay = `0.0479`, Dissatisfaction = `0.0613`.
- **Segment Lift@20%:** Low Traffic `2.24x`, Medium Traffic `1.84x`, High Traffic `1.22x`, Jam `1.20x`.

## 4. Explainable AI (`src/xai_explainer.py`)
- Uses `shap.TreeExplainer` on both the fitted `HistGradientBoostingRegressor` and the `RandomForestClassifier` (unwrapped from `CalibratedClassifierCV`).
- Computes global mean `|SHAP|` importance and per-order local waterfall contributions (`impact_min` and `impact_risk`) plus plain-English operational narratives.

## 5. Preparation Time Prediction (`src/prep_time_model.py`)
- Trained strictly on order-intake features (`number_of_items`, `order_value`, `hour`, `restaurant_rating`, `distance_km`, `traffic`, `weather`)—excluding `estimated_delivery_min` and `actual_delivery_min`.
- **Honest Empirical Observation:** `Ridge Regression` achieved `MAE = 5.13 min`, `RMSE = 6.29 min`, $R^2 = -0.0038$. Because the synthetic prototype generator sampled `preparation_time_min` independently (`Normal(22.0, 6.5)`), order-intake features alone do not explain kitchen-queue variance; true kitchen POS backlog signals are required in production.

## 6. Chronological Demand Forecasting (`src/demand_forecasting.py`)
- Uses deterministic 30-day temporal overlay preserving canonical hourly distributions; validated strictly chronologically (Days 0–23 train, Days 24–29 test).
- **`HistGradientBoosting`:** `Hourly MAE = 1.98 orders`, `Hourly RMSE = 2.91 orders`, beating `Seasonal Naive` (`RMSE = 3.20`) and `Ridge` (`RMSE = 3.35`).

## 7. Isolation Forest Anomaly Detection (`src/anomaly_detection.py`)
- `IsolationForest(n_estimators=150, contamination=0.04)` over distance, prep time, actual delivery, estimated delivery, and ETA discrepancy.
- Detected `220` anomalies (`4.0%` of 5,500 orders), led by `Abnormal Delivery Duration + Unusual Transit Distance` (`42`) and `Extreme ETA Underestimation + Abnormal Delivery Duration` (`38`).
