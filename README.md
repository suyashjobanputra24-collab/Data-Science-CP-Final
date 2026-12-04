# Pro-Level Food Delivery Intelligence, Delay Prediction & Customer Satisfaction Risk Analytics

A comprehensive, production-grade Machine Learning and Operational Decision Support platform developed for the **Third-Year Computer Engineering Data Science Capstone Project**.

This platform advances beyond basic predictions by integrating **Multi-Model Machine Learning Benchmarks**, **Inductive Split Conformal Prediction** for finite-sample uncertainty quantification, **Cost-Sensitive Class Balancing** with Platt probability calibration, and a **Multi-Factor Delivery Risk Priority Algorithm** with an interactive decision-support web dashboard.

---

## 1. Key Highlights & Measured Empirical Results

All metrics reported below were experimentally measured on held-out test splits with fixed random seed (`seed=42`) using 5,500 canonical delivery records:

- **Delivery Time Prediction Benchmark (Held-out Test $N=1,100$):**
  - **Best Model (`HistGradientBoosting`):** **MAE = 2.59 min**, **RMSE = 3.32 min**, **$R^2 = 0.9406$**, Median AE = 2.21 min, MAPE = 6.08%.
  - *Baseline Linear Regression:* MAE = 2.98 min, RMSE = 3.89 min, $R^2 = 0.9181$.
  - *Improvement:* **13.1% reduction in MAE** and **14.7% reduction in RMSE** over baseline.
- **Customer Satisfaction Risk Modeling (Held-out Test $N=968$):**
  - *Baseline Default Random Forest:* Accuracy = 91.84%, but suffered a severe minority blind spot: **Recall on dissatisfied = only 36.70%** (missed 69 out of 109 dissatisfied customers).
  - **Balanced HistGradientBoosting:** Boosted dissatisfied **Recall to 65.14%** (Macro F1 = 0.7780, ROC-AUC = 0.8967).
  - **Calibrated Balanced Random Forest:** Dissatisfied Precision = **70.67%**, ROC-AUC = **0.9068**, and **Brier Calibration Score = 0.0622**.
- **Distribution-Free Uncertainty Quantification (Split Conformal Prediction):**
  - **Nominal Coverage Target:** 90.0%
  - **Empirical Measured Coverage:** **89.45%** on 1,100 unseen orders (gap: $-0.55\%$, within finite-sample variance).
  - **Conformal Error Margin ($q_{0.90}$):** $\pm 5.20$ minutes (Average Interval Width: 10.41 min).
- **Custom Decision Support Framework (Composite Priority Score $S \in [0, 100]$):**
  - Synthesizes $P(\text{Delay} > 40\text{m})$, $P(\text{Dissat})$, delay severity, and conformal uncertainty to triage dispatches into four operational tiers (Low, Moderate, High, Critical).
  - Evaluated on test orders with 62.2% base failure rate: Top-10% queue precision = **61.1%**, capturing critical operational failures proactively before delivery completion.
- **Verification & Code Quality:**
  - **13/13 automated unit & integration tests passing** (`tests/test_suite.py`).
  - Strict zero target leakage (pre-dispatch features only).
  - Zero hardcoded metrics in dashboard (all metrics dynamically ingested from `outputs/model_outputs.json`).

---

## 2. System Architecture & Directory Layout

```text
c:/VIT/TY/DS/CP/
│
├── .venv/                                # Python 3.13 virtual environment
├── data/
│   ├── food_delivery_prototype_raw.csv    # Raw prototype dataset with simulated flaws (5,530 rows)
│   └── food_delivery_prototype_cleaned.csv# Cleaned dataset post-deduplication & winsorization (5,500 rows)
│
├── outputs/
│   ├── charts/                           # 12 high-resolution (300 DPI) publication-quality charts
│   │   ├── avg_rating_by_delivery_group.png
│   │   ├── conformal_coverage_intervals.png   [NEW] Conformal prediction bounds vs actual
│   │   ├── confusion_matrix.png
│   │   ├── correlation_heatmap.png
│   │   ├── customer_rating_distribution.png
│   │   ├── delivery_time_boxplot.png
│   │   ├── delivery_time_histogram.png
│   │   ├── delivery_time_vs_customer_rating.png
│   │   ├── distance_vs_delivery_time.png
│   │   ├── feature_importance.png
│   │   ├── model_comparison_classification.png [NEW] Classifier benchmark & calibration
│   │   └── model_comparison_regression.png    [NEW] Multi-model regression benchmark
│   ├── model_metrics.txt                 # Detailed benchmark metrics and regression logs
│   ├── model_outputs.json                # Complete benchmark payload consumed by the dashboard
│   ├── sample_data.json                  # Top-100 prioritized order queue for live dashboard inspection
│   ├── analysis_report.txt               # Executive operational report & recommendations
│   └── feature_importance.csv            # Gini feature importances
│
├── src/
│   ├── __init__.py                       # Package definition
│   ├── config.py                         # Centralized paths, seeds, thresholds, and weights
│   ├── data_loader.py                    # Dataset loading, schema validation, and size guards
│   ├── data_cleaning.py                  # Deduplication, winsorization, and missing-value imputation
│   ├── exploratory_analysis.py           # Descriptive statistics, distributions, and EDA plots
│   ├── statistical_analysis.py           # Pearson/Spearman hypothesis testing & correlation
│   ├── regression_model.py               # Baseline Multiple Linear Regression pipeline
│   ├── satisfaction_model.py             # Baseline Random Forest satisfaction classifier
│   ├── conformal_prediction.py           # [NEW] Inductive Split Conformal Prediction engine
│   ├── risk_intelligence.py              # [NEW] Multi-factor priority score & operational queue engine
│   ├── model_comparison.py               # [NEW] Multi-model benchmarks, calibration, ablation & queue lift
│   └── recommendations.py                # Rule-based operational recommendations engine
│
├── tests/
│   ├── __init__.py
│   └── test_suite.py                     # [NEW] 13 automated unit & integration tests
│
├── docs/
│   ├── PROJECT_REPORT.md                 # [NEW] 17-section comprehensive academic project report
│   ├── ALGORITHM_DESIGN.md               # [NEW] Mathematical algorithm specification & pseudocode
│   ├── EXPERIMENTS.md                    # [NEW] Full experimental logs, ablation studies & segment errors
│   └── VIVA_PREPARATION.md               # [NEW] Examiner Q&A, conceptual definitions & defense notes
│
├── assets/
│   ├── app.js                            # Dynamic dashboard logic, simulator, and table filter
│   └── style.css                         # Glassmorphism styling, responsive layout, risk badges
│
├── index.html                            # Interactive decision-support web dashboard
├── start_dashboard.py                    # Web dashboard HTTP server launcher (port 8000)
├── start_dashboard.bat                   # One-click Windows batch launcher
├── main.py                               # Terminal interface with 10 options and CLI automation
├── PROJECT_STATUS.md                     # Engineering audit findings, roadmap, and milestone tracking
├── requirements.txt                      # Project dependency specification
├── .gitignore                            # Cache, environment, and temp exclusions
└── README.md                             # This documentation guide
```

---

## 3. Dataset Schema & Ethical Provenance

> **Academic Simulation Disclosure:**  
> The dataset (`food_delivery_prototype_raw.csv`) contains 5,500 canonical records generated with a fixed seed (`seed=42`) using mathematically modeled distributions (peak order hours, non-linear traffic delays, weather-induced bottlenecks). It serves as an academic prototype for college evaluation. In compliance with academic integrity guidelines, findings represent simulated prototype results and are not fabricated as real industrial data.

### Feature Schema (14 Attributes)
| Column Name | Type | Temporal Stage | Description |
| :--- | :--- | :--- | :--- |
| `order_id` | String | Pre-order | Unique identifier (`ORD-10000` to `ORD-15500`) |
| `distance_km` | Float | Pre-dispatch | Road distance between restaurant and customer (0.8–22.0 km) |
| `preparation_time_min` | Float | Dispatch | Kitchen food preparation time (8.0–52.0 min) |
| `traffic` | Categorical | Dispatch | Traffic status (`Low`, `Medium`, `High`, `Jam`) |
| `weather` | Categorical | Dispatch | Weather condition (`Clear`, `Cloudy`, `Rainy`, `Foggy`, `Stormy`) |
| `hour` | Integer | Pre-order | Hour of order placement (0 to 23, lunch/dinner peaks) |
| `number_of_items` | Integer | Pre-order | Total meal items in order (1 to 10) |
| `order_value` | Float | Pre-order | Total transaction value in INR (₹100 to ₹3,500) |
| `restaurant_rating` | Float | Pre-order | Historic merchant rating (3.0 to 5.0) |
| `courier_rating` | Float | Pre-dispatch | Delivery partner service rating (3.0 to 5.0) |
| `estimated_delivery_min`| Float | Baseline | Algorithmic ETA computed by baseline platform |
| `actual_delivery_min` | Float | **Target 1** | Ground truth elapsed delivery time in minutes |
| `customer_rating` | Float | Auxiliary | Customer rating (1 to 5 stars); 661 unrated kept as NaN |
| `satisfaction` | Categorical | **Target 2** | `Satisfied` ($\ge 4$ stars) or `Not Satisfied` ($< 4$ stars) |

---

## 4. Setup & Execution Guide

### Prerequisites
- Windows 10/11 operating system
- Python 3.13 or 3.14 (Virtual environment configured at `.\.venv\`)
- PowerShell terminal

### 1. Run Automated Unit & Integration Tests
Execute the 13-test automated test suite verifying schema validation, leakage prevention, conformal ordering, and risk score boundaries:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```
*Expected Output: `Ran 13 tests in 0.214s ... OK`*

### 2. Run the Full End-to-End Pipeline Automatically
To execute the complete data cleaning, multi-model benchmarking, conformal calibration, risk scoring, report generation, and JSON export in non-interactive mode:

```powershell
.\.venv\Scripts\python.exe main.py --auto
```

### 3. Launch the Interactive Decision-Support Web Dashboard
To start the local HTTP server and view the dynamic glassmorphic dashboard:

```powershell
.\.venv\Scripts\python.exe start_dashboard.py
```
*Then open your browser at: `http://localhost:8000`*

Alternatively, double-click `start_dashboard.bat`.

### 4. Interactive Terminal Menu
To explore individual modules interactively:

```powershell
.\.venv\Scripts\python.exe main.py
```
Menu options:
- **1.** Run Complete Analysis Pipeline
- **2.** Data Cleaning & Quality Control
- **3.** Exploratory Data Analysis & Visualizations
- **4.** Statistical Correlation & Hypothesis Testing
- **5.** Train Multiple Linear Regression Baseline
- **6.** Train Random Forest Satisfaction Classifier
- **7.** Run Advanced Multi-Model Benchmarking & Conformal Risk Intelligence
- **8.** Generate Operational Recommendations
- **9.** Launch Interactive Web Dashboard
- **10.** Exit

---

## 5. Detailed Academic Documentation

Comprehensive technical documentation is provided in the [`docs/`](file:///c:/VIT/TY/DS/CP/docs/) directory:

1. **[Academic Project Report (`docs/PROJECT_REPORT.md`)](file:///c:/VIT/TY/DS/CP/docs/PROJECT_REPORT.md):**  
   The complete 17-section capstone report including Abstract, Problem Formulation, Algorithmic Framework, Conformal Mathematical Proofs, Multi-Model Comparisons, Complexity Analysis, Limitations, and Citations.
2. **[Algorithm Design Specification (`docs/ALGORITHM_DESIGN.md`)](file:///c:/VIT/TY/DS/CP/docs/ALGORITHM_DESIGN.md):**  
   Detailed formulation of the Delivery Risk Intelligence Prioritization Algorithm, finite-sample conformal adjustment formulas, component weights, boundary condition safeguards, pseudocode, and scalability latency analysis.
3. **[Empirical Experiments Log (`docs/EXPERIMENTS.md`)](file:///c:/VIT/TY/DS/CP/docs/EXPERIMENTS.md):**  
   Scientific record of all experiments: Regression benchmarks, Classification cost-sensitive balancing, Conformal coverage across traffic segments, Queue Lift analysis (Precision@K), and Component Ablation study.
4. **[Viva Voce Preparation & Q&A Guide (`docs/VIVA_PREPARATION.md`)](file:///c:/VIT/TY/DS/CP/docs/VIVA_PREPARATION.md):**  
   Examiner questions and bulletproof answers explaining why Python was chosen, MAE vs RMSE, Class Imbalance vs Accuracy, Conformal Prediction exchangeability, why Feature Importance $\ne$ Causality, and project boundaries.

---

## 6. Research Integrity & Non-Negotiable Standards

- **Zero Fabricated Metrics:** Every metric in this repository is directly computed from actual executions on the canonical dataset.
- **Strict Leakage Prevention:** Pre-dispatch models strictly forbid `actual_delivery_min`, `customer_rating`, and final `satisfaction`.
- **Honest Uncertainty Communication:** Conformal intervals are framed under the finite-sample exchangeability assumption.
- **Causality Boundaries:** High feature importance is documented as predictive correlation, not proven causality.
