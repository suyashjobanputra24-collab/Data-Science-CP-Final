"""
Integration & API Tests for the Simplified Data Science Dashboard:
Food Delivery Time Prediction and Customer Satisfaction Risk Intelligence
"""

import unittest
from fastapi.testclient import TestClient

from backend.app.main import app
from backend.app.services.ml_service import ml_service


class TestDashboardAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)

    def test_health_and_dataset_counts(self):
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertTrue(data["ml_initialized"])
        self.assertEqual(data["raw_records"], 100500)
        self.assertEqual(data["cleaned_records"], 100000)

    def test_overview_metrics_match_dataset(self):
        r = self.client.get("/api/overview")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["kpis"]["total_cleaned_orders"], 100000)
        self.assertGreater(len(body["regression_comparison"]), 0)
        self.assertGreater(len(body["sample_test_predictions"]), 0)

    def test_data_analysis_payload(self):
        r = self.client.get("/api/data-analysis")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["cleaning_summary"]["duplicates_removed"], 500)
        self.assertGreater(body["cleaning_summary"]["unrated_orders_preserved_nan"], 10000)
        self.assertGreater(len(body["descriptive_stats"]), 0)
        self.assertGreater(len(body["charts"]), 0)

    def test_delivery_time_and_satisfaction_predictions(self):
        payload = {
            "distance_km": 6.5,
            "preparation_time_min": 24.0,
            "traffic": "Jam",
            "weather": "Rainy",
            "hour": 20,
            "number_of_items": 3,
            "order_value": 650.0,
            "restaurant_rating": 4.1,
            "courier_rating": 4.2,
        }
        r1 = self.client.post("/api/predict/delivery-time", json=payload)
        self.assertEqual(r1.status_code, 200)
        d1 = r1.json()
        self.assertLessEqual(d1["conformal_lower_min"], d1["predicted_delivery_min"])
        self.assertLessEqual(d1["predicted_delivery_min"], d1["conformal_upper_min"])
        self.assertIn("shap_explanation", d1)

        r2 = self.client.post("/api/predict/satisfaction", json=payload)
        self.assertEqual(r2.status_code, 200)
        self.assertIn("dissatisfaction_probability", r2.json())

    def test_satisfaction_analysis_and_queue_lift(self):
        r = self.client.get("/api/satisfaction-analysis")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        q = body["queue_evaluation"]
        self.assertGreater(q["cutoffs"]["top_20%"]["operational_lift"], 1.1)
        self.assertGreater(q["ranking_metrics"]["pr_auc_failure"], q["baseline_failure_rate"])
        self.assertGreater(len(body["priority_queue_sample"]), 0)

    def test_what_if_simulator(self):
        r = self.client.post(
            "/api/simulate",
            json={
                "distance_km": 7.0,
                "preparation_time_min": 25.0,
                "traffic": "Jam",
                "weather": "Stormy",
                "order_volume_per_hr": 36,
                "kitchen_capacity_per_hr": 30,
                "courier_availability_pct": 80,
            },
        )
        self.assertEqual(r.status_code, 200)
        self.assertIn("causal_disclaimer", r.json())
        self.assertGreater(r.json()["operational_load_offset_min"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
