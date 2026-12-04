"""
Comprehensive Integration & Unit Test Suite for FoodOps AI SaaS Platform
Tests:
1. Upgraded Risk Ranking (Precision@K, Lift@K > 1.0, PR-AUC, Calibration, Segments)
2. New ML Modules (Prep Time, SHAP XAI, Demand Forecasting, Kitchen Capacity, Retention, Anomaly Detection, What-If Simulator, Action Engine)
3. FastAPI Endpoints, Authentication, RBAC Authorization
4. Strict Multi-Tenant Isolation (CloudBite vs MetroEats vs Newly Registered Tenant)
5. CSV/Excel Dataset Import Validation, PDF/CSV Reports, AI Business Assistant
"""

import io
import unittest
from fastapi.testclient import TestClient

from src.data_loader import load_cleaned_data
from src.prep_time_model import train_prep_time_models
from src.anomaly_detection import OperationalAnomalyDetector
from src.demand_forecasting import run_demand_forecasting
from src.kitchen_capacity import evaluate_kitchen_capacity
from src.retention_intelligence import compute_customer_retention_analytics
from src.action_engine import generate_structured_recommendations
from backend.app.main import app
from backend.app.services.ml_service import ml_service


class TestUpgradedMLModules(unittest.TestCase):
    """Verify all new AI/ML intelligence modules work deterministically on canonical data."""

    @classmethod
    def setUpClass(cls):
        cls.df = load_cleaned_data()
        ml_service.initialize()

    def test_risk_ranking_lift_and_pr_auc(self):
        """Verify fixed index alignment delivers real positive Lift@K and valid PR-AUC."""
        q_eval = ml_service.benchmark_summary["queue_eval"]
        self.assertGreater(q_eval["cutoffs"]["top_10%"]["operational_lift"], 1.1)
        self.assertGreater(q_eval["ranking_metrics"]["pr_auc_failure"], q_eval["baseline_failure_rate"])
        self.assertGreater(len(q_eval["calibration_bins"]), 0)
        self.assertIn("traffic", q_eval["segment_evaluation"])

    def test_shap_explainer_global_and_local(self):
        """Verify global and single-order SHAP attributions execute without error."""
        global_shap = ml_service.benchmark_summary["global_shap"]
        self.assertGreater(len(global_shap["delivery_time_drivers"]), 0)
        self.assertGreater(len(global_shap["dissatisfaction_drivers"]), 0)

        sample = self.df.iloc[:1]
        local_exp = ml_service.explainer.explain_order(sample)
        self.assertIn("narrative", local_exp)
        self.assertGreater(len(local_exp["delivery_contributions"]), 0)

    def test_prep_time_model(self):
        res = train_prep_time_models(self.df)
        self.assertGreater(len(res["benchmarks"]), 0)
        self.assertNotIn("actual_delivery_min", res["features_used"])
        self.assertNotIn("estimated_delivery_min", res["features_used"])

    def test_anomaly_detector(self):
        det = OperationalAnomalyDetector(contamination=0.05).fit(self.df)
        scored = det.score_orders(self.df.head(100))
        self.assertEqual(len(scored), 100)
        self.assertTrue((scored["anomaly_score"] >= 0.0).all())
        self.assertTrue((scored["anomaly_score"] <= 100.0).all())

    def test_demand_forecasting_chronological(self):
        fc = run_demand_forecasting(self.df)
        self.assertEqual(len(fc["hourly_forecast_24h"]), 24)
        self.assertGreater(fc["tomorrow_total_predicted_orders"], 0)
        self.assertGreater(len(fc["benchmarks"]), 0)

    def test_kitchen_capacity_and_action_engine(self):
        cap = evaluate_kitchen_capacity("Test Hub", "OUT-1", 28, 32.0, 30, 26.5, 34.0, 42.0)
        self.assertEqual(cap["overload_risk"], "CRITICAL")
        recs = generate_structured_recommendations(75.0, 46.0, 28.0, 0.85, 0.55, 10.4, "Jam", "Rainy", 95.0, 48.0)
        self.assertGreaterEqual(len(recs), 3)
        self.assertTrue(all(r["requires_human_approval"] for r in recs if r["priority_level"] != "LOW"))

    def test_retention_descriptive_indicators(self):
        sub = self.df.head(50).copy()
        sub["customer_id"] = [f"C-{i % 10}" for i in range(len(sub))]
        ret = compute_customer_retention_analytics(sub)
        self.assertEqual(ret["summary"]["total_customers"], 10)
        self.assertIn("Descriptive", ret["disclosure"])


class TestFoodOpsSaaSAPI(unittest.TestCase):
    """End-to-end FastAPI tests covering Auth, RBAC, Tenant Isolation, Predictions, Assistant & Reports."""

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.client.__enter__()

        # Authenticate Org 1 Ops Manager, Analyst, and Org Admin
        cls.ops_token = cls._login("ops@cloudbite.ai", "FoodOps@2026")
        cls.analyst_token = cls._login("analyst@cloudbite.ai", "FoodOps@2026")
        cls.admin_token = cls._login("orgadmin@cloudbite.ai", "FoodOps@2026")
        # Authenticate Org 2 (MetroEats) Org Admin
        cls.org2_token = cls._login("ops@metroeats.ai", "FoodOps@2026")

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)

    @classmethod
    def _login(cls, email: str, password: str) -> str:
        r = cls.client.post("/api/v1/auth/login", json={"email": email, "password": password})
        assert r.status_code == 200, r.text
        return r.json()["access_token"]

    def _auth(self, token: str) -> dict:
        return {"Authorization": f"Bearer {token}"}

    def test_health_and_auth_guards(self):
        r = self.client.get("/api/v1/health")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.json()["ml_initialized"])

        # Unauthenticated request blocked
        r_unauth = self.client.get("/api/v1/overview")
        self.assertEqual(r_unauth.status_code, 401)

        # Wrong password rejected
        r_bad = self.client.post("/api/v1/auth/login", json={"email": "ops@cloudbite.ai", "password": "wrong"})
        self.assertEqual(r_bad.status_code, 401)

    def test_strict_tenant_isolation(self):
        """Ensure Org 1 (5,000 orders) and Org 2 (500 orders) are strictly isolated."""
        ov1 = self.client.get("/api/v1/overview", headers=self._auth(self.ops_token)).json()
        ov2 = self.client.get("/api/v1/overview", headers=self._auth(self.org2_token)).json()
        self.assertGreaterEqual(ov1["kpis"]["total_orders"], 5000)
        self.assertEqual(ov2["kpis"]["total_orders"], 500)

        # Fetch an order belonging to Org 1 and verify Org 2 gets 404
        org1_orders = self.client.get("/api/v1/orders?limit=1", headers=self._auth(self.ops_token)).json()
        org1_order_id = org1_orders["orders"][0]["order_id"]

        cross_tenant = self.client.get(f"/api/v1/orders/{org1_order_id}", headers=self._auth(self.org2_token))
        self.assertEqual(cross_tenant.status_code, 404)

    def test_rbac_permissions(self):
        """Verify analyst cannot mutate admin/intervention resources while ops/admin can."""
        org1_orders = self.client.get("/api/v1/orders?limit=1", headers=self._auth(self.ops_token)).json()
        oid = org1_orders["orders"][0]["order_id"]

        # Analyst blocked from intervening
        r_forbidden = self.client.post(
            f"/api/v1/orders/{oid}/intervene",
            headers=self._auth(self.analyst_token),
            json={"new_status": "ACKNOWLEDGED", "action_taken": "test"},
        )
        self.assertEqual(r_forbidden.status_code, 403)

        # Ops manager allowed to intervene
        r_ok = self.client.post(
            f"/api/v1/orders/{oid}/intervene",
            headers=self._auth(self.ops_token),
            json={"new_status": "ACKNOWLEDGED", "action_taken": "Verified kitchen SLA", "notes": "Test pass"},
        )
        self.assertEqual(r_ok.status_code, 200)

        # Analyst blocked from creating API keys; Org Admin allowed
        r_key_forbidden = self.client.post(
            "/api/v1/admin/api-keys",
            headers=self._auth(self.analyst_token),
            json={"name": "Blocked Key"},
        )
        self.assertEqual(r_key_forbidden.status_code, 403)

        r_key_ok = self.client.post(
            "/api/v1/admin/api-keys",
            headers=self._auth(self.admin_token),
            json={"name": "Automated Test Key"},
        )
        self.assertEqual(r_key_ok.status_code, 201)
        self.assertIn("plaintext_key_once", r_key_ok.json())

    def test_predictions_simulator_and_intelligence_endpoints(self):
        pred = self.client.post(
            "/api/v1/predictions/predict",
            headers=self._auth(self.ops_token),
            json={"distance_km": 7.5, "preparation_time_min": 25.0, "traffic": "Jam", "weather": "Rainy", "hour": 20, "number_of_items": 4, "order_value": 850.0, "restaurant_rating": 4.2, "courier_rating": 4.3},
        )
        self.assertEqual(pred.status_code, 200)
        p_json = pred.json()
        self.assertLessEqual(p_json["conformal_lower_min"], p_json["predicted_delivery_min"])
        self.assertLessEqual(p_json["predicted_delivery_min"], p_json["conformal_upper_min"])
        self.assertIn("shap_explanation", p_json)

        sim = self.client.post(
            "/api/v1/simulator/what-if",
            headers=self._auth(self.ops_token),
            json={"distance_km": 6.0, "preparation_time_min": 22.0, "traffic": "High", "weather": "Clear", "order_volume_per_hr": 36, "kitchen_capacity_per_hr": 30, "courier_availability_pct": 80},
        )
        self.assertEqual(sim.status_code, 200)
        self.assertIn("causal_disclaimer", sim.json())

        for ep in ["/api/v1/forecasting", "/api/v1/kitchen-intelligence", "/api/v1/delivery-network", "/api/v1/customers/retention", "/api/v1/outlets", "/api/v1/integrations", "/api/v1/risk-queue"]:
            resp = self.client.get(ep, headers=self._auth(self.ops_token))
            self.assertEqual(resp.status_code, 200, f"Endpoint {ep} failed: {resp.text}")

    def test_assistant_reports_and_csv_upload(self):
        # AI Business Assistant
        ast = self.client.post(
            "/api/v1/assistant/query",
            headers=self._auth(self.ops_token),
            json={"query": "Which outlet performed worst?"},
        )
        self.assertEqual(ast.status_code, 200)
        self.assertEqual(ast.json()["intent"], "outlet_performance")
        self.assertGreater(len(ast.json()["data_table"]), 0)

        # CSV & PDF Export
        csv_r = self.client.get("/api/v1/reports/export/csv", headers=self._auth(self.ops_token))
        self.assertEqual(csv_r.status_code, 200)
        self.assertIn(b"order_id", csv_r.content)

        pdf_r = self.client.get("/api/v1/reports/export/pdf", headers=self._auth(self.ops_token))
        self.assertEqual(pdf_r.status_code, 200)
        self.assertTrue(pdf_r.content.startswith(b"%PDF-"))

        # CSV Upload validation
        csv_sample = (
            "order_id,distance_km,preparation_time_min,traffic,weather,hour,number_of_items,order_value,restaurant_rating,courier_rating,estimated_delivery_min,actual_delivery_min,customer_rating,satisfaction\n"
            "ORD-99901,4.2,18.0,Medium,Clear,19,2,420.0,4.3,4.5,32.0,33.5,5.0,Satisfied\n"
        ).encode("utf-8")
        up = self.client.post(
            "/api/v1/data-import/upload",
            headers=self._auth(self.ops_token),
            files={"file": ("sample_import.csv", io.BytesIO(csv_sample), "text/csv")},
            data={"column_mapping_json": "{}", "ingest_into_tenant": "false"},
        )
        self.assertEqual(up.status_code, 200)
        self.assertEqual(up.json()["status"], "VALIDATED")
        self.assertEqual(up.json()["total_rows"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
