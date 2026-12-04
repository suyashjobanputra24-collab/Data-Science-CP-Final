"""
Unified AI & ML Intelligence Service for FoodOps AI
Bridges the canonical ML modules in `src/` with the FastAPI SaaS platform:
- Delivery Time Regression (HistGradientBoosting + 5-model benchmark)
- Split Conformal Prediction (90% finite-sample bounds)
- Satisfaction Risk Classifier (Calibrated Balanced Random Forest)
- Preparation Time Predictor
- SHAP Global & Individual Explainability
- Isolation Forest Anomaly Detection
- Chronological Demand Forecasting
- Risk Queue Evaluation (Precision@K, Lift@K, PR-AUC, Calibration, Ablation)
- What-If Scenario Simulator & Action Engine
"""

from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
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
)
from src.data_loader import load_cleaned_data, load_raw_data, CLEANED_DATA_PATH
from src.data_cleaning import clean_dataset
from src.conformal_prediction import ConformalPredictor
from src.risk_intelligence import DeliveryRiskIntelligenceEngine
from src.xai_explainer import FoodOpsExplainer
from src.prep_time_model import train_prep_time_models
from src.anomaly_detection import OperationalAnomalyDetector
from src.demand_forecasting import run_demand_forecasting
from src.scenario_simulator import simulate_what_if_scenario
from src.action_engine import generate_structured_recommendations


class FoodOpsMLService:
    """Singleton ML engine initialized once on server startup."""

    def __init__(self) -> None:
        self.initialized: bool = False
        self.df_clean: Optional[pd.DataFrame] = None
        self.reg_pipeline: Optional[Pipeline] = None
        self.conformal: Optional[ConformalPredictor] = None
        self.clf_pipeline: Optional[Any] = None
        self.risk_engine: Optional[DeliveryRiskIntelligenceEngine] = None
        self.explainer: Optional[FoodOpsExplainer] = None
        self.prep_time_bundle: Optional[Dict[str, Any]] = None
        self.anomaly_detector: Optional[OperationalAnomalyDetector] = None
        self.demand_forecast_bundle: Optional[Dict[str, Any]] = None
        self.benchmark_summary: Dict[str, Any] = {}

    def initialize(self) -> None:
        if self.initialized:
            return

        if CLEANED_DATA_PATH.exists():
            df = load_cleaned_data()
        else:
            raw = load_raw_data()
            df, _ = clean_dataset(raw, save_path=CLEANED_DATA_PATH, verbose=False)

        self.df_clean = df

        # 1. Regression + Split Conformal Prediction
        reg_df = df.dropna(subset=[REGRESSION_TARGET]).copy()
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

        # 2. Calibrated Satisfaction Classifier
        clf_df = df.dropna(subset=[CLASSIFICATION_TARGET]).copy()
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

        # 3. Risk Intelligence Engine & Queue Evaluation
        self.risk_engine = DeliveryRiskIntelligenceEngine(
            regression_pipeline=self.reg_pipeline,
            conformal_predictor=self.conformal,
            satisfaction_classifier=self.clf_pipeline,
            sla_threshold_min=SLA_DELIVERY_THRESHOLD_MIN,
            residual_std=cal_residual_std,
        )

        common_idx = X_test_reg.index.intersection(X_test_clf.index)
        queue_eval = self.risk_engine.evaluate_prioritization_queue(
            X_test=df.loc[common_idx, NUMERICAL_FEATURES + CATEGORICAL_FEATURES],
            y_test_delivery=df.loc[common_idx, REGRESSION_TARGET],
            y_test_satisfaction=df.loc[common_idx, CLASSIFICATION_TARGET],
            top_k_pcts=[0.10, 0.20, 0.30],
        )

        # 4. SHAP Explainability
        self.explainer = FoodOpsExplainer(self.reg_pipeline, self.clf_pipeline, X_train_reg, max_background=100)
        global_shap = self.explainer.compute_global_importance(X_test_reg, max_rows=180)

        # 5. Preparation Time Model
        self.prep_time_bundle = train_prep_time_models(df)

        # 6. Isolation Forest Anomaly Detector
        self.anomaly_detector = OperationalAnomalyDetector(contamination=0.04, random_state=RANDOM_SEED)
        self.anomaly_detector.fit(df)
        anomaly_summary = self.anomaly_detector.summarize(df)

        # 7. Demand Forecasting
        self.demand_forecast_bundle = run_demand_forecasting(df)

        self.benchmark_summary = {
            "conformal_eval": conformal_eval,
            "queue_eval": queue_eval,
            "global_shap": global_shap,
            "prep_time_benchmarks": self.prep_time_bundle["benchmarks"],
            "prep_time_best_model": self.prep_time_bundle["best_model_name"],
            "prep_time_note": self.prep_time_bundle["note"],
            "anomaly_summary": anomaly_summary,
            "calibration_residual_std": round(cal_residual_std, 2),
        }
        self.initialized = True

    def score_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Batch score orders with delivery predictions, prep predictions, risk scores, and anomaly flags."""
        self.initialize()
        features = df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES].copy()

        # Preserve original row order by reindexing back to df.index
        assessed = self.risk_engine.batch_assess(features).reindex(df.index)
        prep_preds = self.prep_time_bundle["best_pipeline"].predict(
            df[self.prep_time_bundle["features_used"]]
        )
        anomaly_df = self.anomaly_detector.score_orders(df)

        out = df.copy()
        out["predicted_prep_min"] = np.round(prep_preds, 1)
        out["predicted_delivery_min"] = assessed["predicted_delivery_min"]
        out["conformal_lower_min"] = assessed["conformal_lower_min"]
        out["conformal_upper_min"] = assessed["conformal_upper_min"]
        out["delay_probability"] = assessed["delay_probability"]
        out["dissatisfaction_probability"] = assessed["dissatisfaction_probability"]
        out["priority_risk_score"] = assessed["priority_risk_score"]
        out["risk_category"] = assessed["risk_category"]
        out["recommended_action"] = assessed["recommended_action"]
        out["is_anomaly"] = anomaly_df["is_anomaly"]
        out["anomaly_score"] = anomaly_df["anomaly_score"]
        out["anomaly_reason"] = anomaly_df["anomaly_reason"]
        return out

    def predict_single_with_explanation(
        self,
        payload: Dict[str, Any],
        kitchen_utilization_pct: float = 70.0,
        outlet_delay_rate_pct: float = 20.0,
    ) -> Dict[str, Any]:
        """Run full AI prediction + prep forecast + SHAP + structured action recommendations."""
        self.initialize()
        prep_est_df = pd.DataFrame([{
            "number_of_items": payload["number_of_items"],
            "order_value": payload["order_value"],
            "hour": payload["hour"],
            "restaurant_rating": payload["restaurant_rating"],
            "distance_km": payload["distance_km"],
            "traffic": payload["traffic"],
            "weather": payload["weather"],
        }])
        predicted_prep = round(float(self.prep_time_bundle["best_pipeline"].predict(prep_est_df)[0]), 1)

        # Use provided prep time or model-predicted prep time
        prep_to_use = float(payload.get("preparation_time_min") or predicted_prep)
        est_eta = float(
            payload.get("estimated_delivery_min")
            or round(prep_to_use * 0.95 + payload["distance_km"] * 3.1 + 4.0, 1)
        )

        feature_df = pd.DataFrame([{
            "distance_km": float(payload["distance_km"]),
            "preparation_time_min": prep_to_use,
            "hour": int(payload["hour"]),
            "number_of_items": int(payload["number_of_items"]),
            "order_value": float(payload["order_value"]),
            "estimated_delivery_min": est_eta,
            "restaurant_rating": float(payload["restaurant_rating"]),
            "courier_rating": float(payload["courier_rating"]),
            "traffic": str(payload["traffic"]),
            "weather": str(payload["weather"]),
        }])

        risk_res = self.risk_engine.assess_order(feature_df)
        shap_exp = self.explainer.explain_order(feature_df)
        structured_recs = generate_structured_recommendations(
            priority_score=risk_res["priority_risk_score"],
            predicted_delivery_min=risk_res["predicted_delivery_min"],
            preparation_time_min=prep_to_use,
            p_delay=risk_res["delay_probability"],
            p_dissat=risk_res["dissatisfaction_probability"],
            interval_width=risk_res["conformal_interval_width_min"],
            traffic=str(payload["traffic"]),
            weather=str(payload["weather"]),
            kitchen_utilization_pct=kitchen_utilization_pct,
            outlet_delay_rate_pct=outlet_delay_rate_pct,
        )

        return {
            "predicted_prep_min": predicted_prep,
            "used_prep_min": round(prep_to_use, 1),
            "baseline_platform_eta_min": est_eta,
            **risk_res,
            "shap_explanation": shap_exp,
            "structured_recommendations": structured_recs,
        }

    def run_what_if(self, params: Dict[str, Any]) -> Dict[str, Any]:
        self.initialize()
        return simulate_what_if_scenario(self.risk_engine, **params)


ml_service = FoodOpsMLService()
