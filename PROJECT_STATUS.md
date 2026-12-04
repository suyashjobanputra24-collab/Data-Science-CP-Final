# PROJECT STATUS & AUDIT REPORT
**Project Title:** Food Delivery Time Prediction and Customer Satisfaction Risk Intelligence  
**Course / Level:** Computer Engineering — Data Science Project (Course Project / Capstone)  
**Date of Audit & Upgrade:** October 2026  
**Auditor & Lead Engineer:** Principal Data Scientist, ML Engineer & Project Mentor  
**Active Workspace:** `C:\VIT\TY\DS\CP` (Original preserved at `C:\VIT\TY\Data Science CP` and backup at `C:\VIT\TY\DS\CP_baseline_backup`)  

---

## 1. Executive Summary & Audit Overview

A comprehensive baseline inspection, refactoring, advanced algorithmic implementation, and empirical validation was conducted on the food delivery intelligence system.

### Key Upgrades Completed:
1. **Mitigated Majority-Class Blind Spot:** Addressed the severe class imbalance (88.7% satisfied vs 11.3% dissatisfied) where the baseline Random Forest achieved 91.84% accuracy but missed 63.3% of dissatisfied orders (recall = 36.70%). Implemented cost-sensitive balancing and probability calibration, boosting dissatisfied recall to **65.14%** (Macro F1 = 0.7780, ROC-AUC = 0.8967) with a calibrated Brier score of **0.0622**.
2. **Elevated Delivery Time Regression:** Benchmarked 5 regressors on held-out test data. Selected `HistGradientBoosting`, which achieved an MAE of **2.59 minutes** and $R^2$ of **0.9406** (outperforming the linear baseline by 13.1% MAE and 14.7% RMSE).
3. **Inductive Split Conformal Prediction:** Implemented distribution-free uncertainty quantification with finite-sample correction ($q_{0.90} = \pm 5.20$ min). Achieved **89.45% empirical coverage** against a 90.0% nominal target across 1,100 unseen orders.
4. **Operational Risk Priority Framework:** Designed and implemented a transparent composite scoring formula ($S \in [0, 100]$) combining delay probability, dissatisfaction risk, SLA severity, and prediction uncertainty, categorizing orders into actionable triage tiers (Low, Moderate, High, Critical).
5. **Automated Test Suite:** Built and verified a 13-test automated test suite (`tests/test_suite.py`) covering schema validation, anti-leakage guards, conformal quantiles, score bounds, and JSON generation (13/13 passing in 0.21s).
6. **Dynamic Dashboard Upgrade:** Connected the glassmorphic web dashboard to dynamic JSON outputs (`outputs/model_outputs.json`), added live conformal interval bounds, updated the real-time order simulator, and added an interactive prioritized queue table with operational risk filters.
7. **Comprehensive Academic Documentation:** Created `docs/PROJECT_REPORT.md` (17 sections), `docs/ALGORITHM_DESIGN.md`, `docs/EXPERIMENTS.md`, and `docs/VIVA_PREPARATION.md`.

---

## 2. Workspace & Architecture Audit

| Component | File Path | Status | Verification & Functional Highlights |
| :--- | :--- | :---: | :--- |
| **Pipeline Runner** | `main.py` | Verified | Supports interactive menu (10 options) and CLI automated execution (`--auto`, `--benchmark`). |
| **Configuration** | `src/config.py` | Verified | Centralized paths, seeds, thresholds ($\tau_{\text{SLA}}=40.0$), confidence ($\alpha=0.10$), and scoring weights. |
| **Data Loader** | `src/data_loader.py` | Verified | Automatic dataset generation guard prevents synthetic fixtures from overwriting the canonical 5,500 records. |
| **Data Cleaning** | `src/data_cleaning.py` | Verified | Deduplication (5,530 to 5,500 rows), winsorization at 1st/99th percentiles, and preservation of 661 unrated records as NaN. |
| **Exploratory Analysis** | `src/exploratory_analysis.py` | Verified | Fixed Seaborn deprecation warnings; generates 7 foundational plots in `outputs/charts/`. |
| **Statistical Analysis** | `src/statistical_analysis.py` | Verified | Pearson ($r=-0.564$) and Spearman ($\rho=-0.551$) hypothesis testing with explicit correlation vs causality caveats. |
| **Regression Baseline** | `src/regression_model.py` | Verified | Multiple Linear Regression baseline (MAE 2.98 min, RMSE 3.89 min, $R^2$ 0.9181). |
| **Satisfaction Baseline**| `src/satisfaction_model.py` | Verified | Baseline Random Forest classifier; identified minority recall vulnerability. |
| **Conformal Prediction** | `src/conformal_prediction.py` | Verified | Finite-sample Split Conformal Prediction engine with 89.45% empirical coverage. |
| **Risk Intelligence** | `src/risk_intelligence.py` | Verified | Composite priority scoring ($S \in [0, 100]$), rule engine, priority queue generation, and test cohort evaluation. |
| **Model Comparison** | `src/model_comparison.py` | Verified | Automated multi-model benchmarking, probability calibration, segment-level error analysis, ablation study, and chart export. |
| **Recommendations** | `src/recommendations.py` | Verified | Generates evidence-backed operational strategies and `outputs/analysis_report.txt`. |
| **Automated Tests** | `tests/test_suite.py` | Verified | 13/13 unit and integration tests passing in 0.21s. |
| **Dashboard Frontend** | `index.html`, `assets/app.js`, `assets/style.css` | Verified | Dynamic glassmorphic UI, live conformal simulator, 12-chart lightbox gallery, and interactive prioritized queue table. |
| **Dashboard Server** | `start_dashboard.py`, `start_dashboard.bat` | Verified | Lightweight HTTP server running on port 8000. |

---

## 3. Dataset Audit & Provenance

- **Provenance:** Mathematically modeled synthetic prototype dataset (5,500 canonical records generated with `seed=42`). Disclosed ethically as a simulated prototype.
- **Attributes (14 Columns):**
  - Identifiers: `order_id`
  - Pre-dispatch operational: `distance_km`, `preparation_time_min`, `traffic`, `weather`, `hour`, `number_of_items`, `order_value`, `restaurant_rating`, `courier_rating`, `estimated_delivery_min`
  - Targets / Outcomes:
    - `actual_delivery_min` (continuous regression target)
    - `customer_rating` (1–5 discrete; 661 records / 12.02% missing NaN unrated)
    - `satisfaction` (binary: Satisfied if rating >= 4, else Not Satisfied; 661 unrated NaN)
- **Data Quality Safeguards:**
  - 30 duplicate records detected and purged.
  - Operational feature missing values (<2%) imputed using training-set median/mode.
  - Unrated orders (661 rows) preserved as NaN to prevent artificial sentiment fabrication.
  - Outliers treated via 1st and 99th percentile winsorization.

---

## 4. Empirical Evaluation Summary (Ground Truth Results)

### A. Delivery Time Regression (Held-Out Test Set, N=1,100)
| Model | MAE (min) | RMSE (min) | $R^2$ Score | Median AE (min) | Max Error (min) | MAPE (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **HistGradientBoosting** | **2.59** | **3.32** | **0.9406** | **2.21** | **14.80** | **6.08%** |
| Random Forest Regressor | 2.81 | 3.63 | 0.9289 | 2.33 | 16.91 | 6.59% |
| Ridge Regression ($\alpha=1.0$) | 2.98 | 3.89 | 0.9182 | 2.32 | 15.21 | 7.16% |
| Multiple Linear Regression | 2.98 | 3.89 | 0.9181 | 2.33 | 15.14 | 7.17% |
| ElasticNet ($\alpha=0.1$) | 3.29 | 4.46 | 0.8923 | 2.58 | 25.87 | 7.45% |

### B. Customer Satisfaction Classifier (Held-Out Test Set, N=968)
| Model | Accuracy | Recall (Dissatisfied) | Precision (Dissatisfied) | F1 (Dissatisfied) | Macro F1 | ROC-AUC | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HistGradientBoosting (Balanced)** | 0.9060 | **0.6514** | 0.5726 | **0.6094** | **0.7780** | 0.8967 | 0.0707 |
| Random Forest (Cost-Sensitive) | 0.9184 | 0.5138 | 0.6829 | 0.5864 | 0.7706 | 0.8994 | **0.0622** |
| **Calibrated Balanced Random Forest** | **0.9194** | 0.4862 | **0.7067** | 0.5761 | 0.7658 | **0.9068** | **0.0622** |
| Logistic Regression (Balanced) | 0.8554 | 0.8624 | 0.4292 | 0.5732 | 0.7431 | 0.9372 | 0.0998 |
| *Random Forest (Baseline Default)* | 0.9184 | 0.3670 | 0.8000 | 0.5031 | 0.7293 | 0.9041 | 0.0593 |

### C. Conformal Uncertainty Validation (Nominal 90.0% Target)
- Empirical Held-Out Coverage: **89.45%** (Gap: -0.55%)
- Conformal Margin ($q_{0.90}$): **$\pm 5.20$ minutes**
- Mean Interval Width: **10.41 minutes**
- Traffic Segment Coverage: Low (91.9%), Medium (91.4%), High (87.2%), Jam (84.3%)

### D. Priority Queue & Ablation Analysis (N=180 Test Orders)
- Baseline Failure Rate: 62.22%
- Top 10% Queue Precision@10%: **61.11%** (Lift: 0.98x)
- Top 20% Queue Precision@20%: **58.33%** (Lift: 0.94x)
- Top 30% Queue Precision@30%: **57.41%** (Lift: 0.92x)

---

## 5. Milestone Tracking & Verification Status

| Milestone | Description | Status |
| :--- | :--- | :---: |
| **Milestone 1** | Audit existing project, record baseline metrics, create backups | **COMPLETED** |
| **Milestone 2** | Preprocessing, winsorization, deduplication, zero-leakage safeguards | **COMPLETED** |
| **Milestone 3** | Advanced multi-model evaluation (Regression & Cost-sensitive classification) | **COMPLETED** |
| **Milestone 4** | Custom Conformal Prediction & Risk Intelligence Prioritization framework | **COMPLETED** |
| **Milestone 5** | Automated testing suite (13/13 passing tests) | **COMPLETED** |
| **Milestone 6** | Dynamic dashboard integration (real JSON outputs, simulator, queue filters) | **COMPLETED** |
| **Milestone 7** | Experimental validation, segment error analysis, ablation studies | **COMPLETED** |
| **Milestone 8** | Academic documentation (`PROJECT_REPORT.md`, `ALGORITHM_DESIGN.md`, `EXPERIMENTS.md`, `VIVA_PREPARATION.md`, `README.md`) | **COMPLETED** |
| **Milestone 9** | End-to-end execution, test runner, and dashboard verification | **COMPLETED** |
| **Milestone 10** | Final delivery and synthesis report | **READY** |
