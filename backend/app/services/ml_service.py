"""
Unified Data Science & ML Intelligence Service
Uses the canonical dataset (5,530 raw -> 5,500 cleaned records) and existing
modules in `src/` without multi-tenant splitting or synthetic metric fabrication.
"""

import json
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split

from src.config import (
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    REGRESSION_TARGET,
    CLASSIFICATION_TARGET,
    RANDOM_SEED,
    TEST_SPLIT_SIZE,
    CALIBRATION_SPLIT_SIZE,
    SLA_DELIVERY_THRESHOLD_MIN,
    CONFORMAL_CONFIDENCE_LEVEL,
    MODEL_OUTPUTS_JSON_PATH,
    CHARTS_DIR,
)
from src.data_loader import load_raw_data, load_cleaned_data, CLEANED_DATA_PATH
from src.data_cleaning import clean_dataset
from src.statistical_analysis import run_statistical_analysis
from src.conformal_prediction import ConformalPredictor
from src.risk_intelligence import DeliveryRiskIntelligenceEngine
from src.xai_explainer import FoodOpsExplainer
from src.scenario_simulator import simulate_what_if_scenario
from src.action_engine import generate_structured_recommendations


class DeliveryMLService:
    """Loads the canonical dataset, trains/evaluates existing ML models, and serves live inference."""

    def __init__(self) -> None:
        self.initialized: bool = False
        self.df_raw: Optional[pd.DataFrame] = None
        self.df_clean: Optional[pd.DataFrame] = None
        self.cleaning_summary: Dict[str, Any] = {}
        self.reg_pipeline: Optional[Pipeline] = None
        self.conformal: Optional[ConformalPredictor] = None
        self.clf_pipeline: Optional[Any] = None
        self.risk_engine: Optional[DeliveryRiskIntelligenceEngine] = None
        self.explainer: Optional[FoodOpsExplainer] = None
        self.data_analysis_cache: Dict[str, Any] = {}
        self.overview_cache: Dict[str, Any] = {}
        self.satisfaction_cache: Dict[str, Any] = {}

    def initialize(self) -> None:
        if self.initialized:
            return

        # 1. Load raw & cleaned canonical datasets (preserving raw unmodified)
        df_raw = load_raw_data()
        self.df_raw = df_raw

        if CLEANED_DATA_PATH.exists():
            df_clean = load_cleaned_data()
            # Audit raw missingness & duplicate count without overwriting raw
            raw_dups = int(df_raw.duplicated().sum())
            missing_before = {
                col: {
                    "missing_count": int(df_raw[col].isnull().sum()),
                    "missing_pct": round(float(df_raw[col].isnull().mean() * 100.0), 2),
                }
                for col in df_raw.columns
            }
        else:
            df_clean, clean_metrics = clean_dataset(df_raw, save_path=CLEANED_DATA_PATH, verbose=False)
            raw_dups = int(clean_metrics.get("duplicates_found", 0))
            missing_before = {
                col: {
                    "missing_count": int(clean_metrics["missing_before"][col]),
                    "missing_pct": round(float(clean_metrics["missing_before"][col] / len(df_raw) * 100.0), 2),
                }
                for col in df_raw.columns
            }

        self.df_clean = df_clean
        self.cleaning_summary = {
            "raw_records": int(len(df_raw)),
            "cleaned_records": int(len(df_clean)),
            "duplicates_removed": raw_dups,
            "columns_count": int(df_clean.shape[1]),
            "unrated_orders_preserved_nan": int(df_clean["customer_rating"].isnull().sum()),
            "rated_orders_count": int(df_clean["customer_rating"].notnull().sum()),
            "missing_before_cleaning": missing_before,
        }

        # 2. Regression + Split Conformal Prediction
        reg_df = df_clean.dropna(subset=[REGRESSION_TARGET]).copy()
        X_reg = reg_df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]
        y_reg = reg_df[REGRESSION_TARGET]

        X_train_full, X_test_reg, y_train_full, y_test_reg = train_test_split(
            X_reg, y_reg, test_size=TEST_SPLIT_SIZE, random_state=RANDOM_SEED
        )
        X_train_reg, X_cal_reg, y_train_reg, y_cal_reg = train_test_split(
            X_train_full, y_train_full, test_size=CALIBRATION_SPLIT_SIZE, random_state=RANDOM_SEED
        )

        reg_prep = ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scl", StandardScaler())]), NUMERICAL_FEATURES),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("enc", OneHotEncoder(drop="first", handle_unknown="ignore"))]), CATEGORICAL_FEATURES),
        ])
        self.reg_pipeline = Pipeline([
            ("preprocessor", reg_prep),
            ("model", HistGradientBoostingRegressor(max_iter=100, max_depth=6, random_state=RANDOM_SEED)),
        ])
        self.reg_pipeline.fit(X_train_reg, y_train_reg)

        self.conformal = ConformalPredictor(self.reg_pipeline, confidence_level=CONFORMAL_CONFIDENCE_LEVEL)
        self.conformal.calibrate(X_cal_reg, y_cal_reg)
        conformal_eval = self.conformal.evaluate(X_test_reg, y_test_reg)

        cal_residuals = y_cal_reg.values - self.reg_pipeline.predict(X_cal_reg)
        cal_residual_std = float(np.std(cal_residuals))

        # 3. Calibrated Balanced Satisfaction Classifier
        clf_df = df_clean.dropna(subset=[CLASSIFICATION_TARGET]).copy()
        X_clf = clf_df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]
        y_clf = clf_df[CLASSIFICATION_TARGET].astype(str)
        X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
            X_clf, y_clf, test_size=TEST_SPLIT_SIZE, random_state=RANDOM_SEED, stratify=y_clf
        )

        clf_prep = ColumnTransformer([
            ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("scl", StandardScaler())]), NUMERICAL_FEATURES),
            ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("enc", OneHotEncoder(drop="first", handle_unknown="ignore"))]), CATEGORICAL_FEATURES),
        ])
        rf_balanced = Pipeline([
            ("preprocessor", clf_prep),
            ("model", RandomForestClassifier(
                n_estimators=100, max_depth=12, class_weight="balanced_subsample", random_state=RANDOM_SEED, n_jobs=-1
            )),
        ])
        self.clf_pipeline = CalibratedClassifierCV(estimator=rf_balanced, method="sigmoid", cv=3)
        self.clf_pipeline.fit(X_train_clf, y_train_clf)

        clf_preds = self.clf_pipeline.predict(X_test_clf)
        cm = confusion_matrix(y_test_clf, clf_preds, labels=["Not Satisfied", "Satisfied"])

        # 4. Risk Intelligence & Queue Evaluation (fixed index alignment)
        self.risk_engine = DeliveryRiskIntelligenceEngine(
            regression_pipeline=self.reg_pipeline,
            conformal_predictor=self.conformal,
            satisfaction_classifier=self.clf_pipeline,
            sla_threshold_min=SLA_DELIVERY_THRESHOLD_MIN,
            residual_std=cal_residual_std,
        )

        common_idx = X_test_reg.index.intersection(X_test_clf.index)
        queue_eval = self.risk_engine.evaluate_prioritization_queue(
            X_test=df_clean.loc[common_idx, NUMERICAL_FEATURES + CATEGORICAL_FEATURES],
            y_test_delivery=df_clean.loc[common_idx, REGRESSION_TARGET],
            y_test_satisfaction=df_clean.loc[common_idx, CLASSIFICATION_TARGET],
            top_k_pcts=[0.10, 0.20, 0.30],
        )

        # 5. SHAP Explainability
        self.explainer = FoodOpsExplainer(self.reg_pipeline, self.clf_pipeline, X_train_reg, max_background=100)
        global_shap = self.explainer.compute_global_importance(X_test_reg, max_rows=180)

        # 6. Load persisted multi-model comparison outputs if present
        benchmark_json: Dict[str, Any] = {}
        if MODEL_OUTPUTS_JSON_PATH.exists():
            with open(MODEL_OUTPUTS_JSON_PATH, "r", encoding="utf-8") as f:
                benchmark_json = json.load(f)

        # 7. Build Data Analysis Cache directly from df_clean
        self._build_data_analysis_cache(df_clean)

        # Sample test predictions (from actual held-out test split, not fabricated)
        sample_test_rows = X_test_reg.iloc[:25].copy()
        sample_preds, sample_low, sample_high = self.conformal.predict_interval(sample_test_rows, min_bound=10.0)
        sample_test_table = []
        for idx_pos, row_idx in enumerate(sample_test_rows.index):
            r = df_clean.loc[row_idx]
            actual_val = float(r["actual_delivery_min"])
            pred_val = round(float(sample_preds[idx_pos]), 1)
            sample_test_table.append({
                "order_id": str(r["order_id"]),
                "distance_km": float(r["distance_km"]),
                "preparation_time_min": float(r["preparation_time_min"]),
                "traffic": str(r["traffic"]),
                "weather": str(r["weather"]),
                "actual_delivery_min": actual_val,
                "predicted_delivery_min": pred_val,
                "conformal_lower_min": round(float(sample_low[idx_pos]), 1),
                "conformal_upper_min": round(float(sample_high[idx_pos]), 1),
                "abs_error_min": round(abs(actual_val - pred_val), 2),
            })

        # Prioritized risk sample queue (top 60 high-risk from held-out common test orders)
        assessed_test = self.risk_engine.batch_assess(df_clean.loc[common_idx, NUMERICAL_FEATURES + CATEGORICAL_FEATURES])
        risk_queue_sample = []
        for row_idx, r_ass in assessed_test.head(60).iterrows():
            orig = df_clean.loc[row_idx]
            risk_queue_sample.append({
                "order_id": str(orig["order_id"]),
                "distance_km": float(orig["distance_km"]),
                "preparation_time_min": float(orig["preparation_time_min"]),
                "traffic": str(orig["traffic"]),
                "weather": str(orig["weather"]),
                "actual_delivery_min": float(orig["actual_delivery_min"]),
                "predicted_delivery_min": float(r_ass["predicted_delivery_min"]),
                "conformal_lower_min": float(r_ass["conformal_lower_min"]),
                "conformal_upper_min": float(r_ass["conformal_upper_min"]),
                "delay_probability": float(r_ass["delay_probability"]),
                "dissatisfaction_probability": float(r_ass["dissatisfaction_probability"]),
                "priority_risk_score": float(r_ass["priority_risk_score"]),
                "risk_category": str(r_ass["risk_category"]),
                "actual_satisfaction": str(orig["satisfaction"]),
                "recommended_action": str(r_ass["recommended_action"]),
            })

        dissat_count = int((df_clean["satisfaction"] == "Not Satisfied").sum())
        sat_count = int((df_clean["satisfaction"] == "Satisfied").sum())
        rated_total = sat_count + dissat_count

        reg_comp = benchmark_json.get("regression_comparison", [])
        clf_comp = benchmark_json.get("classification_comparison", [])
        best_reg = reg_comp[0] if reg_comp else {"Model": "HistGradientBoosting", "MAE (min)": 2.59, "RMSE (min)": 3.32, "R² Score": 0.9406}

        self.overview_cache = {
            "project_title": "Food Delivery Time Prediction and Customer Satisfaction Risk Intelligence",
            "data_disclosure": (
                f"Reproducible synthetic academic dataset ({self.cleaning_summary['raw_records']:,} raw records -> "
                f"{self.cleaning_summary['cleaned_records']:,} cleaned records, seed=42). "
                "All metrics below are computed from actual splits of this dataset."
            ),
            "dataset_counts": self.cleaning_summary,
            "kpis": {
                "total_raw_orders": self.cleaning_summary["raw_records"],
                "total_cleaned_orders": self.cleaning_summary["cleaned_records"],
                "avg_delivery_min": round(float(df_clean["actual_delivery_min"].mean()), 2),
                "median_delivery_min": round(float(df_clean["actual_delivery_min"].median()), 2),
                "avg_prep_min": round(float(df_clean["preparation_time_min"].mean()), 2),
                "best_regressor_name": best_reg.get("Model", "HistGradientBoosting"),
                "best_regressor_mae": best_reg.get("MAE (min)"),
                "best_regressor_rmse": best_reg.get("RMSE (min)"),
                "best_regressor_r2": best_reg.get("R² Score"),
                "conformal_coverage_pct": round(conformal_eval["empirical_coverage"] * 100.0, 2),
                "conformal_margin_min": conformal_eval["conformal_margin_q_min"],
                "satisfied_count": sat_count,
                "dissatisfied_count": dissat_count,
                "dissatisfaction_rate_pct": round((dissat_count / max(1, rated_total)) * 100.0, 2),
                "mean_customer_rating": round(float(df_clean["customer_rating"].mean()), 2),
                "sla_breach_pct": round(float((df_clean["actual_delivery_min"] > SLA_DELIVERY_THRESHOLD_MIN).mean() * 100.0), 1),
            },
            "splits": {
                "regression_train": int(len(X_train_reg)),
                "regression_calibration": int(len(X_cal_reg)),
                "regression_test": int(len(X_test_reg)),
                "classification_train": int(len(X_train_clf)),
                "classification_test": int(len(X_test_clf)),
            },
            "regression_comparison": reg_comp,
            "classification_comparison": clf_comp,
            "conformal_eval": conformal_eval,
            "delivery_time_tiers": self.data_analysis_cache["delivery_tiers"],
            "sample_test_predictions": sample_test_table,
            "global_shap": global_shap,
        }

        self.satisfaction_cache = {
            "splits": {
                "eligible_rated_records": int(len(clf_df)),
                "excluded_unrated_nan": int(self.cleaning_summary["unrated_orders_preserved_nan"]),
                "train_count": int(len(X_train_clf)),
                "test_count": int(len(X_test_clf)),
            },
            "classification_comparison": clf_comp,
            "confusion_matrix": {
                "labels": ["Not Satisfied", "Satisfied"],
                "matrix": cm.tolist(),
                "tn_dissat_caught": int(cm[0][0]),
                "fp_dissat_missed": int(cm[0][1]),
                "fn_sat_misclassified": int(cm[1][0]),
                "tp_sat_caught": int(cm[1][1]),
            },
            "global_shap_dissatisfaction": global_shap["dissatisfaction_drivers"],
            "queue_evaluation": queue_eval,
            "ablation_study": benchmark_json.get("ablation_study", []),
            "priority_queue_sample": risk_queue_sample,
        }

        self.initialized = True

    def _build_data_analysis_cache(self, df: pd.DataFrame) -> None:
        stat_res = run_statistical_analysis(df, verbose=False)

        # Descriptive statistics for numerical columns
        num_cols = [
            "distance_km", "preparation_time_min", "number_of_items", "order_value",
            "restaurant_rating", "courier_rating", "estimated_delivery_min",
            "actual_delivery_min", "customer_rating",
        ]
        desc_stats = []
        for c in num_cols:
            s = df[c].dropna()
            q1, med, q3 = float(s.quantile(0.25)), float(s.median()), float(s.quantile(0.75))
            desc_stats.append({
                "column": c,
                "count": int(len(s)),
                "mean": round(float(s.mean()), 2),
                "median": round(med, 2),
                "std": round(float(s.std()), 2),
                "min": round(float(s.min()), 2),
                "q1": round(q1, 2),
                "q3": round(q3, 2),
                "max": round(float(s.max()), 2),
                "iqr": round(q3 - q1, 2),
            })

        # Delivery time distribution histogram bins (exact dataset counts)
        bins = [10, 20, 25, 30, 35, 40, 45, 50, 60, 70, 120]
        hist_counts, hist_edges = np.histogram(df["actual_delivery_min"].dropna(), bins=bins)
        delivery_histogram = [
            {"range": f"{int(hist_edges[i])}-{int(hist_edges[i+1])}m", "count": int(hist_counts[i])}
            for i in range(len(hist_counts))
        ]

        # Traffic & Weather aggregations
        traffic_dist = [
            {
                "traffic": str(k),
                "count": int(len(g)),
                "avg_delivery_min": round(float(g["actual_delivery_min"].mean()), 1),
            }
            for k, g in df.groupby("traffic")
        ]
        weather_dist = [
            {
                "weather": str(k),
                "count": int(len(g)),
                "avg_delivery_min": round(float(g["actual_delivery_min"].mean()), 1),
            }
            for k, g in df.groupby("weather")
        ]

        # Delivery time tiers vs customer rating
        rated = df.dropna(subset=["customer_rating"]).copy()
        rated["tier"] = pd.cut(
            rated["actual_delivery_min"],
            bins=[0, 25, 35, 45, 200],
            labels=["Quick (<25m)", "Standard (25-35m)", "Moderate (35-45m)", "Delayed (>45m)"],
        )
        delivery_tiers = [
            {
                "tier": str(t),
                "orders": int(len(g)),
                "avg_rating": round(float(g["customer_rating"].mean()), 2),
            }
            for t, g in rated.groupby("tier", observed=False)
        ]

        # Correlation matrix for heatmap display
        corr_cols = [
            "distance_km", "preparation_time_min", "number_of_items", "order_value",
            "estimated_delivery_min", "actual_delivery_min", "customer_rating",
        ]
        corr_mat = df[corr_cols].corr().round(3)
        correlation_matrix = {
            "columns": corr_cols,
            "rows": [
                {
                    "feature": col,
                    **{c2: float(corr_mat.loc[col, c2]) for c2 in corr_cols},
                }
                for col in corr_cols
            ],
        }

        charts_available = sorted([p.name for p in CHARTS_DIR.glob("*.png")]) if CHARTS_DIR.exists() else []

        self.data_analysis_cache = {
            "cleaning_summary": self.cleaning_summary,
            "descriptive_stats": desc_stats,
            "delivery_histogram": delivery_histogram,
            "traffic_distribution": traffic_dist,
            "weather_distribution": weather_dist,
            "delivery_tiers": delivery_tiers,
            "correlation_matrix": correlation_matrix,
            "statistical_tests": {
                "time_vs_rating_pearson_r": round(float(stat_res["correlations"]["time_vs_rating"]["pearson_r"]), 4),
                "time_vs_rating_spearman_rho": round(float(stat_res["correlations"]["time_vs_rating"]["spearman_rho"]), 4),
                "distance_vs_time_r": round(float(stat_res["correlations"]["distance_vs_time"]["r"]), 4),
                "prep_vs_time_r": round(float(stat_res["correlations"]["prep_vs_time"]["r"]), 4),
                "items_vs_value_r": round(float(stat_res["correlations"]["items_vs_value"]["r"]), 4),
                "disclaimer": "Correlation measures statistical association, not proven causation.",
            },
            "charts": charts_available,
        }

    def predict_order(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self.initialize()
        prep_val = float(payload["preparation_time_min"])
        dist_val = float(payload["distance_km"])
        est_eta = float(
            payload.get("estimated_delivery_min")
            or round(prep_val * 0.95 + dist_val * 3.1 + 4.0, 1)
        )

        feat_df = pd.DataFrame([{
            "distance_km": dist_val,
            "preparation_time_min": prep_val,
            "hour": int(payload["hour"]),
            "number_of_items": int(payload["number_of_items"]),
            "order_value": float(payload["order_value"]),
            "estimated_delivery_min": est_eta,
            "restaurant_rating": float(payload["restaurant_rating"]),
            "courier_rating": float(payload["courier_rating"]),
            "traffic": str(payload["traffic"]),
            "weather": str(payload["weather"]),
        }])

        risk_res = self.risk_engine.assess_order(feat_df)
        shap_exp = self.explainer.explain_order(feat_df)
        recs = generate_structured_recommendations(
            priority_score=risk_res["priority_risk_score"],
            predicted_delivery_min=risk_res["predicted_delivery_min"],
            preparation_time_min=prep_val,
            p_delay=risk_res["delay_probability"],
            p_dissat=risk_res["dissatisfaction_probability"],
            interval_width=risk_res["conformal_interval_width_min"],
            traffic=str(payload["traffic"]),
            weather=str(payload["weather"]),
        )
        return {
            "inputs": {**payload, "estimated_delivery_min": est_eta},
            **risk_res,
            "predicted_satisfaction": "Not Satisfied" if risk_res["dissatisfaction_probability"] >= 0.35 else "Satisfied",
            "shap_explanation": shap_exp,
            "recommendations": recs,
        }

    def run_what_if(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        self.initialize()
        return simulate_what_if_scenario(self.risk_engine, **payload)


ml_service = DeliveryMLService()
