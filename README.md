# Food Delivery Time Prediction and Customer Satisfaction Risk Intelligence

A Third-Year Computer Engineering Data Science Course Project implementing end-to-end data cleaning, exploratory data analysis, statistical hypothesis testing, multi-model machine learning, **Split Conformal Prediction**, **SHAP Explainability**, and an interactive 5-module web dashboard over **`98,417` cleaned (`98,880` raw) delivery records**.

---

## Dashboard Modules
1. **Overview** — Total records (`98,880` raw → `98,417` cleaned), average delivery duration, `HistGradientBoosting` accuracy (`MAE = 2.30 min`, `RMSE = 2.97 min`, $R^2 = 0.9529$), 90% Conformal coverage (`90.12%`, `±4.72 min`), and dissatisfaction rate across `86,637` rated orders.
2. **Data Analysis** — Raw vs. cleaned counts (`463` duplicates removed), missing-value audit, `11,780` unrated orders preserved as `NaN`, descriptive statistics, Pearson/Spearman tests, correlation heatmap, and 300 DPI EDA charts.
3. **Delivery Time Prediction** — Interactive form calling the trained `HistGradientBoostingRegressor` + 90% Conformal interval + local SHAP explanation + held-out test sample predictions.
4. **Customer Satisfaction Analysis** — Pre-dispatch dissatisfaction risk prediction (`Calibrated Balanced Random Forest`), confusion matrix (`N = 17,328`), local SHAP risk drivers, and prioritized risk queue (`PR-AUC = 0.9864`, `1.73x` Lift@K).
5. **What-if Simulator** — Interactive sensitivity simulator for distance, prep time, traffic, weather, volume/capacity, and rider availability (explicitly labeled as a model-based simulation, not guaranteed causation).

---

## Quick Start on Windows

### 1. Run the Web Dashboard
*(If cloning fresh from GitHub, install dependencies and build the frontend once: `pip install -r requirements.txt` and `cd frontend; npm install; npm run build; cd ..`)*
```powershell
.\.venv\Scripts\python.exe run_foodops.py
```
Open **`http://127.0.0.1:8000`** in your browser (`http://127.0.0.1:8000/api/docs` for FastAPI docs).

### 2. Run the Python ML Pipeline (CLI)
```powershell
.\.venv\Scripts\python.exe main.py --auto
```

### 3. Run All Automated Tests
```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

---

## Data Provenance Disclosure
The active dataset ([food_delivery_orders_raw.csv](file:///c:/VIT/TY/DS/CP/data/food_delivery_orders_raw.csv)) is a **reproducible synthetic academic dataset (`98,880` raw rows → `98,417` cleaned rows, `seed=42`)**. The original 5,500-record prototype ([food_delivery_prototype_raw.csv](file:///c:/VIT/TY/DS/CP/data/food_delivery_prototype_raw.csv)) remains preserved untouched in `data/`. Every metric and chart in the dashboard is computed directly from the active dataset with zero hardcoded or fabricated metrics.
