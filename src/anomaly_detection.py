"""
Anomaly Detection Module for FoodOps AI
Uses Isolation Forest to identify anomalous orders (extreme prep times,
abnormal delivery durations, severe ETA discrepancies, and multi-factor outliers).
"""

from typing import Dict, Any, List
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from src.config import RANDOM_SEED


ANOMALY_FEATURES: List[str] = [
    "distance_km",
    "preparation_time_min",
    "actual_delivery_min",
    "estimated_delivery_min",
    "order_value",
]


class OperationalAnomalyDetector:
    """
    Isolation Forest anomaly detector for food delivery operations.
    Identifies unusual preparation bottlenecks, extreme transit delays, and ETA gaps.
    """

    def __init__(self, contamination: float = 0.04, random_state: int = RANDOM_SEED):
        self.contamination = contamination
        self.pipeline = Pipeline([
            ("scaler", StandardScaler()),
            ("iso_forest", IsolationForest(
                n_estimators=150,
                contamination=contamination,
                random_state=random_state,
                n_jobs=-1,
            )),
        ])
        self.feature_means: Dict[str, float] = {}
        self.feature_stds: Dict[str, float] = {}
        self.is_fitted = False

    def _prepare_matrix(self, df: pd.DataFrame) -> pd.DataFrame:
        work = df[ANOMALY_FEATURES].copy()
        for col in ANOMALY_FEATURES:
            work[col] = work[col].fillna(work[col].median() if work[col].notna().any() else 0.0)
        work["eta_discrepancy_min"] = work["actual_delivery_min"] - work["estimated_delivery_min"]
        return work

    def fit(self, df: pd.DataFrame) -> "OperationalAnomalyDetector":
        mat = self._prepare_matrix(df)
        self.pipeline.fit(mat)
        self.feature_means = {c: float(mat[c].mean()) for c in mat.columns}
        self.feature_stds = {c: max(1e-3, float(mat[c].std())) for c in mat.columns}
        self.is_fitted = True
        return self

    def score_orders(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Return DataFrame columns: is_anomaly (bool), anomaly_score (0..100 higher=more anomalous),
        and anomaly_reason (str).
        """
        if not self.is_fitted:
            raise ValueError("OperationalAnomalyDetector must be fitted before scoring.")

        mat = self._prepare_matrix(df)
        preds = self.pipeline.predict(mat)  # -1 = anomaly, 1 = normal
        raw_scores = -self.pipeline.decision_function(mat)  # higher = more anomalous

        # Normalize raw scores smoothly into [0, 100]
        min_s = float(np.min(raw_scores))
        max_s = float(np.max(raw_scores))
        denom = max(1e-6, max_s - min_s)
        norm_scores = np.clip(((raw_scores - min_s) / denom) * 100.0, 0.0, 100.0)

        reasons: List[str] = []
        for idx in range(len(mat)):
            if preds[idx] == 1:
                reasons.append("Normal Operational Profile")
                continue
            row = mat.iloc[idx]
            z_map = {
                "Severe Prep Bottleneck": (row["preparation_time_min"] - self.feature_means["preparation_time_min"]) / self.feature_stds["preparation_time_min"],
                "Abnormal Delivery Duration": (row["actual_delivery_min"] - self.feature_means["actual_delivery_min"]) / self.feature_stds["actual_delivery_min"],
                "Extreme ETA Underestimation": (row["eta_discrepancy_min"] - self.feature_means["eta_discrepancy_min"]) / self.feature_stds["eta_discrepancy_min"],
                "Unusual Transit Distance": (row["distance_km"] - self.feature_means["distance_km"]) / self.feature_stds["distance_km"],
                "High-Value Order Outlier": (row["order_value"] - self.feature_means["order_value"]) / self.feature_stds["order_value"],
            }
            top_reasons = [k for k, z in sorted(z_map.items(), key=lambda x: abs(x[1]), reverse=True) if abs(z) >= 1.5][:2]
            reasons.append(" + ".join(top_reasons) if top_reasons else "Multivariate Operational Outlier")

        out = pd.DataFrame({
            "is_anomaly": preds == -1,
            "anomaly_score": np.round(norm_scores, 1),
            "anomaly_reason": reasons,
        }, index=df.index)
        return out

    def summarize(self, df: pd.DataFrame) -> Dict[str, Any]:
        scored = self.score_orders(df)
        anomalies = scored[scored["is_anomaly"]]
        reason_counts = anomalies["anomaly_reason"].value_counts().head(5).to_dict()
        return {
            "algorithm": "IsolationForest (n_estimators=150)",
            "total_evaluated": int(len(scored)),
            "anomalies_detected": int(len(anomalies)),
            "anomaly_rate_pct": round(float(len(anomalies) / max(1, len(scored)) * 100.0), 2),
            "top_anomaly_patterns": [
                {"pattern": k, "count": int(v)} for k, v in reason_counts.items()
            ],
        }
