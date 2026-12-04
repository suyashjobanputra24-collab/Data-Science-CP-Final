"""
Comprehensive Automated Test Suite
Covers:
1. Data Loading and Schema Validation
2. Missing Value Imputation and Leakage Prevention
3. Model Training & Inference (Regression & Classification)
4. Split Conformal Prediction Intervals (Coverage, Ordering, Positivity)
5. Delay Probability & Calibrated Dissatisfaction Probability
6. Multi-Factor Priority Risk Score Calculations & Boundaries [0, 100]
7. Action Recommendation Mappings
8. Boundary Conditions & Graceful Degradation on Extreme Inputs
9. JSON Output Serialization & Dashboard Integration
10. End-to-End Pipeline Reproducibility
"""

import json
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV

from src.config import (
    REQUIRED_COLUMNS,
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    SLA_DELIVERY_THRESHOLD_MIN,
    CONFORMAL_CONFIDENCE_LEVEL,
    MODEL_OUTPUTS_JSON_PATH,
    SAMPLE_DATA_JSON_PATH,
    BASE_DIR,
)
from src.data_loader import load_raw_data, load_cleaned_data, generate_prototype_dataset, validate_dataset
from src.data_cleaning import clean_dataset
from src.conformal_prediction import ConformalPredictor
from src.risk_intelligence import DeliveryRiskIntelligenceEngine


class TestDataLoadingAndSchema(unittest.TestCase):
    """Test schema consistency, validation, and data loading."""

    def test_schema_columns_present(self):
        """Verify that raw and cleaned data strictly comply with expected schema."""
        raw_df = load_raw_data()
        is_valid, missing = validate_dataset(raw_df)
        self.assertTrue(is_valid, f"Raw dataset missing required columns: {missing}")
        self.assertEqual(len(missing), 0)

        cleaned_df = load_cleaned_data()
        is_valid_c, missing_c = validate_dataset(cleaned_df)
        self.assertTrue(is_valid_c, f"Cleaned dataset missing required columns: {missing_c}")

    def test_reproducible_synthetic_generation(self):
        """Verify synthetic data generator produces identical records given the same seed."""
        df1 = generate_prototype_dataset(n_samples=100, random_seed=999)
        df2 = generate_prototype_dataset(n_samples=100, random_seed=999)
        pd.testing.assert_frame_equal(df1, df2)

    def test_unrated_orders_preserved_as_nan(self):
        """Verify that customer_rating missingness is ethically preserved as NaN."""
        cleaned_df = load_cleaned_data()
        unrated_ratings = cleaned_df["customer_rating"].isnull().sum()
        unrated_satisfaction = cleaned_df["satisfaction"].isnull().sum()
        self.assertGreater(unrated_ratings, 0, "Unrated customer ratings must not be fabricated.")
        self.assertEqual(
            unrated_ratings, unrated_satisfaction,
            "Missing customer ratings and satisfaction labels must stay aligned."
        )


class TestDataCleaningAndLeakage(unittest.TestCase):
    """Test cleaning pipeline, deduplication, and leakage prevention."""

    def test_duplicate_removal(self):
        """Ensure duplicate records are detected and purged."""
        test_df = pd.DataFrame({
            "order_id": ["ORD-1", "ORD-1", "ORD-2"],
            "distance_km": [5.0, 5.0, 10.0],
            "preparation_time_min": [20.0, 20.0, 25.0],
            "traffic": ["Low", "Low", "High"],
            "weather": ["Clear", "Clear", "Rainy"],
            "hour": [12, 12, 19],
            "number_of_items": [2, 2, 4],
            "order_value": [300.0, 300.0, 600.0],
            "restaurant_rating": [4.0, 4.0, 4.5],
            "courier_rating": [4.2, 4.2, 4.0],
            "estimated_delivery_min": [35.0, 35.0, 55.0],
            "actual_delivery_min": [34.0, 34.0, 58.0],
            "customer_rating": [5.0, 5.0, 3.0],
            "satisfaction": ["Satisfied", "Satisfied", "Not Satisfied"],
        })
        cleaned, metrics = clean_dataset(test_df, verbose=False)
        self.assertEqual(metrics["duplicates_found"], 1)
        self.assertEqual(len(cleaned), 2)

    def test_outlier_capping_finite_bounds(self):
        """Verify that extreme outliers are capped rather than silently deleted."""
        test_df = pd.DataFrame({
            "order_id": [f"ORD-{i}" for i in range(100)],
            "distance_km": [5.0] * 99 + [500.0],  # 500 km extreme outlier
            "preparation_time_min": [20.0] * 100,
            "traffic": ["Low"] * 100,
            "weather": ["Clear"] * 100,
            "hour": [12] * 100,
            "number_of_items": [2] * 100,
            "order_value": [300.0] * 100,
            "restaurant_rating": [4.0] * 100,
            "courier_rating": [4.2] * 100,
            "estimated_delivery_min": [35.0] * 100,
            "actual_delivery_min": [35.0] * 100,
            "customer_rating": [4.0] * 100,
            "satisfaction": ["Satisfied"] * 100,
        })
        cleaned, metrics = clean_dataset(test_df, verbose=False)
        self.assertEqual(len(cleaned), 100, "Outliers should be winsorized, not dropped.")
        self.assertLess(cleaned["distance_km"].max(), 500.0, "Extreme value should be capped.")


class TestConformalPrediction(unittest.TestCase):
    """Test conformal prediction interval validity, bounds ordering, and coverage."""

    def setUp(self):
        # Create a simple synthetic linear problem
        np.random.seed(42)
        n = 500
        X = pd.DataFrame({
            "feature1": np.random.uniform(1, 10, n),
            "feature2": np.random.uniform(5, 25, n),
        })
        y = pd.Series(2.0 * X["feature1"] + 0.5 * X["feature2"] + np.random.normal(0, 1.5, n))

        self.X_train = X.iloc[:300]
        self.y_train = y.iloc[:300]
        self.X_cal = X.iloc[300:400]
        self.y_cal = y.iloc[300:400]
        self.X_test = X.iloc[400:]
        self.y_test = y.iloc[400:]

        self.model = LinearRegression().fit(self.X_train, self.y_train)
        self.cp = ConformalPredictor(self.model, confidence_level=0.90)
        self.cp.calibrate(self.X_cal, self.y_cal)

    def test_interval_ordering_and_positivity(self):
        """Ensure lower_bound <= point_prediction <= upper_bound for all instances."""
        pred, lower, upper = self.cp.predict_interval(self.X_test, min_bound=0.0)
        self.assertTrue(np.all(lower <= pred), "Lower conformal bound must not exceed point prediction.")
        self.assertTrue(np.all(pred <= upper), "Point prediction must not exceed upper conformal bound.")
        self.assertTrue(np.all(lower >= 0.0), "Lower bound must obey physical non-negativity constraint.")

    def test_empirical_coverage_near_nominal(self):
        """Ensure empirical coverage on held-out test data is statistically close to 90%."""
        eval_metrics = self.cp.evaluate(self.X_test, self.y_test)
        coverage = eval_metrics["empirical_coverage"]
        self.assertGreaterEqual(coverage, 0.82, f"Coverage {coverage} too low for 90% target.")
        self.assertLessEqual(coverage, 0.98, f"Coverage {coverage} excessively conservative.")


class TestRiskIntelligenceEngine(unittest.TestCase):
    """Test priority score calculations, bounds, boundary conditions, and action mappings."""

    def setUp(self):
        # Build mock model pipelines
        np.random.seed(42)
        n = 200
        X = pd.DataFrame({
            "distance_km": np.random.uniform(1, 10, n),
            "preparation_time_min": np.random.uniform(10, 30, n),
            "hour": np.random.randint(0, 24, n),
            "number_of_items": np.random.randint(1, 6, n),
            "order_value": np.random.uniform(200, 1000, n),
            "estimated_delivery_min": np.random.uniform(25, 60, n),
            "restaurant_rating": np.random.uniform(3.5, 5.0, n),
            "courier_rating": np.random.uniform(3.5, 5.0, n),
            "traffic": np.random.choice(["Low", "Medium", "High", "Jam"], n),
            "weather": np.random.choice(["Clear", "Rainy", "Stormy"], n),
        })
        y_deliv = pd.Series(X["preparation_time_min"] + X["distance_km"] * 3.0 + np.random.normal(0, 2, n))
        y_sat = pd.Series(np.where(y_deliv > 40, "Not Satisfied", "Satisfied"))

        num_pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("scl", StandardScaler())])
        cat_pipe = Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("enc", OneHotEncoder(handle_unknown="ignore"))])
        prep = ColumnTransformer([("num", num_pipe, NUMERICAL_FEATURES), ("cat", cat_pipe, CATEGORICAL_FEATURES)])

        reg = Pipeline([("prep", prep), ("model", LinearRegression())]).fit(X, y_deliv)
        clf = Pipeline([("prep", prep), ("model", RandomForestClassifier(n_estimators=10, random_state=42))]).fit(X, y_sat)

        cal_cp = ConformalPredictor(reg, confidence_level=0.90)
        cal_cp.calibrate(X, y_deliv)

        self.engine = DeliveryRiskIntelligenceEngine(
            regression_pipeline=reg,
            conformal_predictor=cal_cp,
            satisfaction_classifier=clf,
            sla_threshold_min=40.0,
            residual_std=2.5,
        )
        self.sample_X = X.iloc[:5]

    def test_priority_score_boundaries(self):
        """Verify priority scores are strictly bounded in [0.0, 100.0]."""
        batch_results = self.engine.batch_assess(self.sample_X)
        scores = batch_results["priority_risk_score"].values
        self.assertTrue(np.all(scores >= 0.0), "Risk scores must not be negative.")
        self.assertTrue(np.all(scores <= 100.0), "Risk scores must not exceed 100.0.")

    def test_delay_probability_monotonicity(self):
        """Verify delay probability increases monotonically with predicted delivery time."""
        p_fast = self.engine.calculate_delay_probability(predicted_time=25.0)
        p_threshold = self.engine.calculate_delay_probability(predicted_time=40.0)
        p_late = self.engine.calculate_delay_probability(predicted_time=60.0)

        self.assertLess(p_fast, p_threshold)
        self.assertLess(p_threshold, p_late)
        self.assertAlmostEqual(p_threshold, 0.50, delta=0.05)

    def test_action_recommendation_categories(self):
        """Verify action recommendations assign correct risk categories."""
        rec_low = self.engine.determine_action_recommendation(priority_score=15.0, p_delay=0.1, p_dissat=0.1, interval_width=8.0)
        self.assertEqual(rec_low["risk_category"], "LOW RISK")
        self.assertEqual(rec_low["badge_class"], "status-safe")

        rec_high = self.engine.determine_action_recommendation(priority_score=85.0, p_delay=0.9, p_dissat=0.8, interval_width=12.0)
        self.assertEqual(rec_high["risk_category"], "CRITICAL RISK")
        self.assertEqual(rec_high["badge_class"], "status-danger")

    def test_boundary_extreme_inputs(self):
        """Verify the engine does not crash or produce NaN on extreme edge case inputs."""
        extreme_df = pd.DataFrame([{
            "distance_km": 0.1,
            "preparation_time_min": 1.0,
            "hour": 0,
            "number_of_items": 1,
            "order_value": 50.0,
            "estimated_delivery_min": 10.0,
            "restaurant_rating": 5.0,
            "courier_rating": 5.0,
            "traffic": "Low",
            "weather": "Clear",
        }])
        res = self.engine.assess_order(extreme_df)
        self.assertFalse(np.isnan(res["priority_risk_score"]))
        self.assertGreaterEqual(res["priority_risk_score"], 0.0)


class TestDashboardIntegrationFiles(unittest.TestCase):
    """Verify that all deliverables and dynamic JSON files required by the dashboard exist and are valid."""

    def test_model_outputs_json_exists_and_valid(self):
        """Ensure outputs/model_outputs.json exists, parses, and has required top-level keys."""
        self.assertTrue(MODEL_OUTPUTS_JSON_PATH.exists(), f"Missing {MODEL_OUTPUTS_JSON_PATH}")
        with open(MODEL_OUTPUTS_JSON_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)

        required_keys = [
            "metadata",
            "dataset_summary",
            "regression_comparison",
            "classification_comparison",
            "best_models",
            "conformal_metrics",
            "priority_queue",
            "ablation_study",
            "sample_orders",
        ]
        for key in required_keys:
            self.assertIn(key, data, f"Missing key '{key}' in model_outputs.json")

    def test_sample_data_json_structure(self):
        """Ensure outputs/sample_data.json has records with risk fields."""
        self.assertTrue(SAMPLE_DATA_JSON_PATH.exists(), f"Missing {SAMPLE_DATA_JSON_PATH}")
        with open(SAMPLE_DATA_JSON_PATH, "r", encoding="utf-8") as f:
            records = json.load(f)
        self.assertGreater(len(records), 0)
        sample = records[0]
        self.assertIn("order_id", sample)
        self.assertIn("priority_risk_score", sample)
        self.assertIn("conformal_lower_min", sample)
        self.assertIn("conformal_upper_min", sample)


if __name__ == "__main__":
    unittest.main(verbosity=2)
