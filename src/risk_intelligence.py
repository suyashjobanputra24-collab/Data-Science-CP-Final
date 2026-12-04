"""
Delivery Risk Intelligence and Intervention Prioritization Module
Implements the multi-component decision framework:
  1. Point Prediction (Expected Delivery Duration)
  2. Uncertainty Quantification (Distribution-Free Conformal Prediction Intervals)
  3. Calibrated Delay Risk Probability against configurable SLA threshold
  4. Calibrated Customer Dissatisfaction Risk Probability
  5. Multi-Factor Priority Risk Scoring Formula
  6. Operational Action Recommendation Mapping
  7. Priority Queue Ranking and Precision@K Evaluation
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.metrics import average_precision_score, roc_auc_score, brier_score_loss, precision_recall_curve

from src.config import (
    SLA_DELIVERY_THRESHOLD_MIN,
    CONFORMAL_CONFIDENCE_LEVEL,
    DEFAULT_RISK_WEIGHTS,
    RISK_LEVEL_THRESHOLDS,
)
from src.conformal_prediction import ConformalPredictor


class DeliveryRiskIntelligenceEngine:
    """
    Central decision intelligence engine integrating predictive modeling,
    statistical uncertainty bounds, delay probability, customer dissatisfaction risk,
    and priority scoring for proactive food delivery operations.
    """

    def __init__(
        self,
        regression_pipeline: Any,
        conformal_predictor: ConformalPredictor,
        satisfaction_classifier: Any,
        sla_threshold_min: float = SLA_DELIVERY_THRESHOLD_MIN,
        risk_weights: Optional[Dict[str, float]] = None,
        residual_std: float = 3.5,
    ):
        """
        Args:
            regression_pipeline: Fitted delivery time regression pipeline.
            conformal_predictor: Calibrated ConformalPredictor.
            satisfaction_classifier: Calibrated satisfaction classification pipeline.
            sla_threshold_min: Operational delivery time SLA target in minutes.
            risk_weights: Dictionary of weights for risk components (must sum to 1.0).
            residual_std: Standard deviation of regression residuals on calibration set.
        """
        self.regression_pipeline = regression_pipeline
        self.conformal_predictor = conformal_predictor
        self.satisfaction_classifier = satisfaction_classifier
        self.sla_threshold_min = float(sla_threshold_min)
        self.residual_std = max(0.1, float(residual_std))

        weights = risk_weights or DEFAULT_RISK_WEIGHTS.copy()
        total_w = sum(weights.values())
        if not np.isclose(total_w, 1.0, atol=1e-3):
            # Normalize weights to sum strictly to 1.0
            weights = {k: v / total_w for k, v in weights.items()}
        self.risk_weights = weights

    def calculate_delay_probability(self, predicted_time: float) -> float:
        """
        Calculate probability of exceeding SLA delivery threshold using the
        empirical residual distribution modeled via calibrated normal CDF.

        P(Delay > SLA) = P(\\hat{y} + \\epsilon > T_{SLA}) = 1 - \\Phi((T_{SLA} - \\hat{y}) / \\sigma)
        """
        z_score = (predicted_time - self.sla_threshold_min) / self.residual_std
        prob = float(norm.cdf(z_score))
        return float(np.clip(prob, 0.0, 1.0))

    def calculate_dissatisfaction_probability(self, X_single: pd.DataFrame) -> float:
        """
        Calculate calibrated customer dissatisfaction probability.
        Uses predict_proba from the satisfaction classifier for class 'Not Satisfied'.
        """
        try:
            probas = self.satisfaction_classifier.predict_proba(X_single)[0]
            classes = list(self.satisfaction_classifier.classes_)
            if "Not Satisfied" in classes:
                idx = classes.index("Not Satisfied")
                return float(probas[idx])
            else:
                # If negative class is not explicitly named
                return float(probas[0])
        except Exception:
            # Fallback heuristic if classifier probability is unavailable
            pred_class = self.satisfaction_classifier.predict(X_single)[0]
            return 0.85 if pred_class == "Not Satisfied" else 0.15

    def calculate_priority_score(
        self,
        p_delay: float,
        p_dissat: float,
        predicted_time: float,
        interval_width: float,
    ) -> float:
        """
        Calculate transparent, bounded multi-factor priority score in [0, 100].

        Components:
        1. P(Delay): Probability of exceeding delivery threshold.
        2. P(Dissatisfaction): Probability of negative customer rating (<4 stars).
        3. Delay Severity: Normalized projected delay beyond threshold: min(1, max(0, y - SLA)/20 min).
        4. Prediction Uncertainty: Normalized conformal interval width: min(1, width / 25 min).
        """
        severity_ratio = float(np.clip(max(0.0, predicted_time - self.sla_threshold_min) / 20.0, 0.0, 1.0))
        uncertainty_ratio = float(np.clip(interval_width / 25.0, 0.0, 1.0))

        score = 100.0 * (
            self.risk_weights["w_delay"] * p_delay
            + self.risk_weights["w_dissat"] * p_dissat
            + self.risk_weights["w_severity"] * severity_ratio
            + self.risk_weights["w_uncertainty"] * uncertainty_ratio
        )
        return float(np.clip(score, 0.0, 100.0))

    def determine_action_recommendation(
        self,
        priority_score: float,
        p_delay: float,
        p_dissat: float,
        interval_width: float,
    ) -> Dict[str, str]:
        """
        Map risk patterns and priority scores to actionable operational guidance.
        """
        high_uncertainty = interval_width > 18.0

        if priority_score >= RISK_LEVEL_THRESHOLDS["HIGH"]:
            category = "CRITICAL RISK"
            badge_class = "status-danger"
            action = "Dispatch Supervisor Override: Assign high-priority express courier and send immediate real-time ETA notification to customer."
        elif priority_score >= RISK_LEVEL_THRESHOLDS["MODERATE"]:
            category = "HIGH RISK"
            badge_class = "status-warning"
            if p_dissat > p_delay:
                action = "Customer Retention Alert: Proactive app notification with verified kitchen status to mitigate customer dissatisfaction."
            else:
                action = "Transit Buffer Protocol: Expedite courier dispatch and adjust delivery route to bypass congested traffic segments."
        elif priority_score >= RISK_LEVEL_THRESHOLDS["LOW"]:
            category = "MODERATE RISK"
            badge_class = "status-moderate"
            action = "Standard Monitoring: Kitchen prep tracking and routine automated courier milestone checkpoints."
        else:
            category = "LOW RISK"
            badge_class = "status-safe"
            action = "Nominal Lifecycle: Normal dispatch pipeline; expected on-time delivery with high customer satisfaction."

        uncertainty_note = ""
        if high_uncertainty:
            uncertainty_note = " [Flag: Elevated forecast volatility due to adverse weather or traffic conditions; manual check recommended]."

        return {
            "risk_category": category,
            "badge_class": badge_class,
            "recommended_action": action + uncertainty_note,
        }

    def assess_order(self, order_features: pd.DataFrame) -> Dict[str, Any]:
        """
        Run complete risk intelligence evaluation on a single order.

        Args:
            order_features: Single-row DataFrame matching training feature schema.

        Returns:
            Dictionary with point estimate, conformal interval, risks, priority score, and action.
        """
        # 1. Point prediction & Conformal Interval
        y_pred_arr, lower_arr, upper_arr = self.conformal_predictor.predict_interval(
            order_features, min_bound=10.0
        )
        pred_time = float(y_pred_arr[0])
        lower_bound = float(lower_arr[0])
        upper_bound = float(upper_arr[0])
        interval_width = float(upper_bound - lower_bound)

        # 2. Delay Risk Probability
        p_delay = self.calculate_delay_probability(pred_time)

        # 3. Dissatisfaction Risk Probability
        p_dissat = self.calculate_dissatisfaction_probability(order_features)

        # 4. Multi-Factor Priority Score
        score = self.calculate_priority_score(p_delay, p_dissat, pred_time, interval_width)

        # 5. Operational Action Recommendation
        rec = self.determine_action_recommendation(score, p_delay, p_dissat, interval_width)

        return {
            "predicted_delivery_min": round(pred_time, 1),
            "conformal_lower_min": round(lower_bound, 1),
            "conformal_upper_min": round(upper_bound, 1),
            "conformal_interval_width_min": round(interval_width, 1),
            "delay_probability": round(p_delay, 4),
            "dissatisfaction_probability": round(p_dissat, 4),
            "priority_risk_score": round(score, 1),
            "risk_category": rec["risk_category"],
            "badge_class": rec["badge_class"],
            "recommended_action": rec["recommended_action"],
        }

    def batch_assess(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Evaluate and rank a batch of orders for operational queue prioritization.

        Returns:
            DataFrame augmented with predictions, intervals, risk probabilities,
            priority scores, and recommended actions, sorted by priority descending.
        """
        y_pred, lower, upper = self.conformal_predictor.predict_interval(X, min_bound=10.0)
        widths = upper - lower

        # Batch delay probability
        z_scores = (y_pred - self.sla_threshold_min) / self.residual_std
        p_delays = norm.cdf(z_scores)

        # Batch dissatisfaction probability
        classes = list(self.satisfaction_classifier.classes_)
        try:
            probas = self.satisfaction_classifier.predict_proba(X)
            idx = classes.index("Not Satisfied") if "Not Satisfied" in classes else 0
            p_dissats = probas[:, idx]
        except Exception:
            preds = self.satisfaction_classifier.predict(X)
            p_dissats = np.where(preds == "Not Satisfied", 0.85, 0.15)

        # Priority scores
        severity_ratios = np.clip(np.maximum(0.0, y_pred - self.sla_threshold_min) / 20.0, 0.0, 1.0)
        uncertainty_ratios = np.clip(widths / 25.0, 0.0, 1.0)

        scores = 100.0 * (
            self.risk_weights["w_delay"] * p_delays
            + self.risk_weights["w_dissat"] * p_dissats
            + self.risk_weights["w_severity"] * severity_ratios
            + self.risk_weights["w_uncertainty"] * uncertainty_ratios
        )

        categories = []
        badges = []
        actions = []
        for s, pd_val, pds_val, w_val in zip(scores, p_delays, p_dissats, widths):
            rec = self.determine_action_recommendation(s, pd_val, pds_val, w_val)
            categories.append(rec["risk_category"])
            badges.append(rec["badge_class"])
            actions.append(rec["recommended_action"])

        results_df = X.copy()
        results_df["predicted_delivery_min"] = np.round(y_pred, 1)
        results_df["conformal_lower_min"] = np.round(lower, 1)
        results_df["conformal_upper_min"] = np.round(upper, 1)
        results_df["interval_width_min"] = np.round(widths, 1)
        results_df["delay_probability"] = np.round(p_delays, 3)
        results_df["dissatisfaction_probability"] = np.round(p_dissats, 3)
        results_df["priority_risk_score"] = np.round(scores, 1)
        results_df["risk_category"] = categories
        results_df["badge_class"] = badges
        results_df["recommended_action"] = actions

        return results_df.sort_values(by="priority_risk_score", ascending=False)

    def evaluate_prioritization_queue(
        self,
        X_test: pd.DataFrame,
        y_test_delivery: pd.Series,
        y_test_satisfaction: pd.Series,
        top_k_pcts: List[float] = [0.10, 0.20, 0.30],
    ) -> Dict[str, Any]:
        """
        Evaluate whether high-ranked orders in the priority queue actually capture
        real observed operational failures (delays > SLA threshold or customer dissatisfaction).

        Fixes index-alignment so sorted queue rows match exact ground-truth labels, and computes:
        - Precision@K, Recall@K, Lift@K across top K% cutoffs
        - PR-AUC (Average Precision) & ROC-AUC for ranking quality
        - Probability Calibration (Brier score & reliability bins)
        - Threshold Optimization (F1-optimal risk score cutoff)
        - Segment-level queue evaluation (by traffic and weather)
        """
        # Preserve ground truth aligned with X_test index before batch_assess sorts descending
        deliv_aligned = pd.Series(np.asarray(y_test_delivery), index=X_test.index)
        sat_aligned = pd.Series(np.asarray(y_test_satisfaction), index=X_test.index)

        assessed_df = self.batch_assess(X_test)
        assessed_df["actual_delivery_min"] = deliv_aligned.loc[assessed_df.index].values
        assessed_df["actual_satisfaction"] = sat_aligned.loc[assessed_df.index].values

        # Ground truth failure: actual delay > SLA OR actual dissatisfaction
        is_delayed = assessed_df["actual_delivery_min"] > self.sla_threshold_min
        is_dissatisfied = assessed_df["actual_satisfaction"] == "Not Satisfied"
        is_critical_failure = is_delayed | is_dissatisfied

        total_orders = len(assessed_df)
        total_failures = int(is_critical_failure.sum())
        total_delays = int(is_delayed.sum())
        total_dissat = int(is_dissatisfied.sum())

        base_failure_rate = float(total_failures / total_orders) if total_orders > 0 else 0.0
        base_delay_rate = float(total_delays / total_orders) if total_orders > 0 else 0.0
        base_dissat_rate = float(total_dissat / total_orders) if total_orders > 0 else 0.0

        # Ranking quality metrics: PR-AUC & ROC-AUC
        norm_scores = assessed_df["priority_risk_score"].values / 100.0
        y_fail_bin = is_critical_failure.astype(int).values
        y_delay_bin = is_delayed.astype(int).values
        y_dissat_bin = is_dissatisfied.astype(int).values

        pr_auc_failure = float(average_precision_score(y_fail_bin, norm_scores)) if 0 < total_failures < total_orders else base_failure_rate
        roc_auc_failure = float(roc_auc_score(y_fail_bin, norm_scores)) if 0 < total_failures < total_orders else 0.5
        pr_auc_delay = float(average_precision_score(y_delay_bin, assessed_df["delay_probability"].values)) if 0 < total_delays < total_orders else base_delay_rate
        pr_auc_dissat = float(average_precision_score(y_dissat_bin, assessed_df["dissatisfaction_probability"].values)) if 0 < total_dissat < total_orders else base_dissat_rate

        # Calibration metrics (Brier & reliability bins for delay_probability and dissatisfaction_probability)
        brier_delay = float(brier_score_loss(y_delay_bin, assessed_df["delay_probability"].values)) if total_orders > 0 else 0.0
        brier_dissat = float(brier_score_loss(y_dissat_bin, assessed_df["dissatisfaction_probability"].values)) if total_orders > 0 else 0.0

        calibration_bins = []
        bins = [0.0, 0.2, 0.4, 0.6, 0.8, 1.01]
        for idx_b in range(len(bins) - 1):
            mask_b = (assessed_df["delay_probability"] >= bins[idx_b]) & (assessed_df["delay_probability"] < bins[idx_b + 1])
            if mask_b.sum() > 0:
                calibration_bins.append({
                    "bin": f"{int(bins[idx_b]*100)}-{int(min(1.0, bins[idx_b+1])*100)}%",
                    "count": int(mask_b.sum()),
                    "mean_predicted_delay_prob": round(float(assessed_df.loc[mask_b, "delay_probability"].mean()), 3),
                    "observed_delay_rate": round(float(is_delayed.loc[mask_b].mean()), 3),
                })

        # Threshold Optimization (F1-optimal cutoff on priority_risk_score for failure capture)
        best_threshold = 50.0
        best_f1 = 0.0
        if 0 < total_failures < total_orders:
            precisions, recalls, thresholds = precision_recall_curve(y_fail_bin, assessed_df["priority_risk_score"].values)
            f1_vals = np.where((precisions + recalls) > 0, 2 * precisions * recalls / (precisions + recalls), 0.0)
            if len(thresholds) > 0:
                best_idx = int(np.argmax(f1_vals[:-1]))
                best_threshold = float(thresholds[best_idx])
                best_f1 = float(f1_vals[best_idx])

        # Segment-level evaluation by traffic & weather
        segment_eval = {}
        for seg_col in ["traffic", "weather"]:
            if seg_col in assessed_df.columns:
                seg_rows = []
                for seg_val, grp in assessed_df.groupby(seg_col):
                    if len(grp) == 0:
                        continue
                    grp_fail = (grp["actual_delivery_min"] > self.sla_threshold_min) | (grp["actual_satisfaction"] == "Not Satisfied")
                    seg_base = float(grp_fail.mean())
                    top_n = max(1, int(round(len(grp) * 0.20)))
                    top_grp_prec = float(grp_fail.iloc[:top_n].mean())
                    seg_lift = float(top_grp_prec / seg_base) if seg_base > 0 else 1.0
                    seg_rows.append({
                        "segment": str(seg_val),
                        "orders": int(len(grp)),
                        "failure_rate": round(seg_base, 4),
                        "precision_at_20": round(top_grp_prec, 4),
                        "lift_at_20": round(seg_lift, 2),
                        "mean_risk_score": round(float(grp["priority_risk_score"].mean()), 1),
                    })
                segment_eval[seg_col] = seg_rows

        queue_results = {
            "total_test_orders": total_orders,
            "total_observed_failures": total_failures,
            "total_observed_delays": total_delays,
            "total_observed_dissatisfactions": total_dissat,
            "baseline_failure_rate": round(base_failure_rate, 4),
            "baseline_delay_rate": round(base_delay_rate, 4),
            "baseline_dissatisfaction_rate": round(base_dissat_rate, 4),
            "ranking_metrics": {
                "pr_auc_failure": round(pr_auc_failure, 4),
                "roc_auc_failure": round(roc_auc_failure, 4),
                "pr_auc_delay": round(pr_auc_delay, 4),
                "pr_auc_dissatisfaction": round(pr_auc_dissat, 4),
                "brier_delay": round(brier_delay, 4),
                "brier_dissatisfaction": round(brier_dissat, 4),
                "optimal_risk_threshold": round(best_threshold, 1),
                "optimal_f1_at_threshold": round(best_f1, 4),
            },
            "calibration_bins": calibration_bins,
            "segment_evaluation": segment_eval,
            "cutoffs": {},
        }

        # Assessed_df is already sorted descending by priority_risk_score
        for pct in top_k_pcts:
            k = max(1, int(round(total_orders * pct)))
            top_k_subset = assessed_df.iloc[:k]

            failures_in_top_k = int(((top_k_subset["actual_delivery_min"] > self.sla_threshold_min) | (top_k_subset["actual_satisfaction"] == "Not Satisfied")).sum())
            delays_in_top_k = int((top_k_subset["actual_delivery_min"] > self.sla_threshold_min).sum())
            dissat_in_top_k = int((top_k_subset["actual_satisfaction"] == "Not Satisfied").sum())

            precision_at_k = float(failures_in_top_k / k)
            recall_at_k = float(failures_in_top_k / total_failures) if total_failures > 0 else 0.0
            lift = float(precision_at_k / base_failure_rate) if base_failure_rate > 0 else 1.0

            queue_results["cutoffs"][f"top_{int(pct*100)}%"] = {
                "orders_evaluated_k": k,
                "failures_captured": failures_in_top_k,
                "delays_captured": delays_in_top_k,
                "dissatisfactions_captured": dissat_in_top_k,
                "precision_at_k": round(precision_at_k, 4),
                "recall_at_k": round(recall_at_k, 4),
                "operational_lift": round(lift, 2),
            }

        return queue_results
