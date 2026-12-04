"""
Explainable AI (SHAP) Module for FoodOps AI
Provides global and individual (local) explanations for both:
1. Delivery Time Prediction (HistGradientBoostingRegressor)
2. Customer Dissatisfaction Risk (RandomForest / Gradient Boosted Classifier)
"""

from typing import Dict, Any, List, Optional, Tuple
import numpy as np
import pandas as pd
import shap

from src.config import NUMERICAL_FEATURES, CATEGORICAL_FEATURES


def _extract_feature_names(preprocessor: Any) -> List[str]:
    """Extract ordered human-readable feature names from a fitted ColumnTransformer."""
    names: List[str] = []
    for name, trans, cols in preprocessor.transformers_:
        if name == "remainder" and trans == "drop":
            continue
        if hasattr(trans, "named_steps"):
            last_step = list(trans.named_steps.values())[-1]
            if hasattr(last_step, "get_feature_names_out"):
                names.extend(list(last_step.get_feature_names_out(cols)))
            else:
                names.extend(list(cols))
        elif hasattr(trans, "get_feature_names_out"):
            names.extend(list(trans.get_feature_names_out(cols)))
        else:
            names.extend(list(cols))
    return names


def _prettify_feature_name(raw_name: str) -> str:
    """Convert encoded feature names into readable operational labels."""
    mapping = {
        "distance_km": "Transit Distance (km)",
        "preparation_time_min": "Kitchen Prep Time (min)",
        "hour": "Order Hour",
        "number_of_items": "Item Count",
        "order_value": "Order Value (INR)",
        "estimated_delivery_min": "Platform Baseline ETA (min)",
        "restaurant_rating": "Restaurant Rating",
        "courier_rating": "Courier Rating",
        "traffic_Low": "Traffic: Low",
        "traffic_Medium": "Traffic: Medium",
        "traffic_Jam": "Traffic: Jam",
        "traffic_High": "Traffic: High",
        "weather_Clear": "Weather: Clear",
        "weather_Cloudy": "Weather: Cloudy",
        "weather_Foggy": "Weather: Foggy",
        "weather_Rainy": "Weather: Rainy",
        "weather_Stormy": "Weather: Stormy",
    }
    return mapping.get(raw_name, raw_name.replace("_", " ").title())


class FoodOpsExplainer:
    """
    Unified SHAP explainer for FoodOps AI regression and classification pipelines.
    """

    def __init__(
        self,
        reg_pipeline: Any,
        clf_pipeline: Any,
        background_X: pd.DataFrame,
        max_background: int = 120,
    ):
        self.reg_pipeline = reg_pipeline
        self.clf_pipeline = clf_pipeline

        bg_sample = background_X.iloc[:min(max_background, len(background_X))].copy()

        # 1. Regression SHAP setup
        self.reg_prep = reg_pipeline.named_steps["preprocessor"]
        self.reg_model = reg_pipeline.named_steps["model"]
        self.reg_feature_names = _extract_feature_names(self.reg_prep)
        bg_reg_trans = self.reg_prep.transform(bg_sample)
        if hasattr(bg_reg_trans, "toarray"):
            bg_reg_trans = bg_reg_trans.toarray()

        try:
            self.reg_explainer = shap.TreeExplainer(self.reg_model)
            self._reg_uses_tree = True
        except Exception:
            self.reg_explainer = shap.Explainer(self.reg_model.predict, bg_reg_trans)
            self._reg_uses_tree = False

        # 2. Classification SHAP setup (unwrap CalibratedClassifierCV if present)
        base_clf_pipe = clf_pipeline
        if hasattr(clf_pipeline, "calibrated_classifiers_") and len(clf_pipeline.calibrated_classifiers_) > 0:
            base_clf_pipe = clf_pipeline.calibrated_classifiers_[0].estimator

        self.clf_prep = base_clf_pipe.named_steps["preprocessor"]
        self.clf_model = base_clf_pipe.named_steps["model"]
        self.clf_feature_names = _extract_feature_names(self.clf_prep)
        classes = list(base_clf_pipe.classes_)
        self.dissat_class_idx = classes.index("Not Satisfied") if "Not Satisfied" in classes else 0

        bg_clf_trans = self.clf_prep.transform(bg_sample)
        if hasattr(bg_clf_trans, "toarray"):
            bg_clf_trans = bg_clf_trans.toarray()

        try:
            self.clf_explainer = shap.TreeExplainer(self.clf_model)
            self._clf_uses_tree = True
        except Exception:
            self.clf_explainer = shap.Explainer(
                lambda x: self.clf_model.predict_proba(x)[:, self.dissat_class_idx],
                bg_clf_trans,
            )
            self._clf_uses_tree = False

        self._global_cache: Optional[Dict[str, Any]] = None

    def _compute_reg_shap(self, X: pd.DataFrame) -> Tuple[np.ndarray, float]:
        X_t = self.reg_prep.transform(X)
        if hasattr(X_t, "toarray"):
            X_t = X_t.toarray()
        sv = self.reg_explainer(X_t)
        vals = np.asarray(sv.values)
        base = float(np.mean(sv.base_values))
        return vals, base

    def _compute_clf_shap(self, X: pd.DataFrame) -> Tuple[np.ndarray, float]:
        X_t = self.clf_prep.transform(X)
        if hasattr(X_t, "toarray"):
            X_t = X_t.toarray()
        sv = self.clf_explainer(X_t)
        vals = np.asarray(sv.values)
        # TreeExplainer on binary RF often returns shape (n_samples, n_features, 2)
        if vals.ndim == 3:
            vals = vals[:, :, self.dissat_class_idx]
            base_vals = np.asarray(sv.base_values)
            base = float(np.mean(base_vals[:, self.dissat_class_idx])) if base_vals.ndim == 2 else float(np.mean(base_vals))
        else:
            base = float(np.mean(sv.base_values))
        return vals, base

    def compute_global_importance(self, X_sample: pd.DataFrame, max_rows: int = 200) -> Dict[str, Any]:
        """Compute mean absolute SHAP importance for both regression and classification."""
        if self._global_cache is not None:
            return self._global_cache

        sub = X_sample[NUMERICAL_FEATURES + CATEGORICAL_FEATURES].iloc[:min(max_rows, len(X_sample))]
        reg_vals, _ = self._compute_reg_shap(sub)
        clf_vals, _ = self._compute_clf_shap(sub)

        reg_mean = np.mean(np.abs(reg_vals), axis=0)
        clf_mean = np.mean(np.abs(clf_vals), axis=0)

        reg_global = sorted(
            [
                {
                    "feature": f,
                    "label": _prettify_feature_name(f),
                    "mean_abs_shap": round(float(v), 4),
                }
                for f, v in zip(self.reg_feature_names, reg_mean)
            ],
            key=lambda x: x["mean_abs_shap"],
            reverse=True,
        )

        clf_global = sorted(
            [
                {
                    "feature": f,
                    "label": _prettify_feature_name(f),
                    "mean_abs_shap": round(float(v), 4),
                }
                for f, v in zip(self.clf_feature_names, clf_mean)
            ],
            key=lambda x: x["mean_abs_shap"],
            reverse=True,
        )

        self._global_cache = {
            "method": "SHAP TreeExplainer",
            "sample_size": len(sub),
            "delivery_time_drivers": reg_global,
            "dissatisfaction_drivers": clf_global,
        }
        return self._global_cache

    def explain_order(self, X_single: pd.DataFrame) -> Dict[str, Any]:
        """Generate local SHAP attribution breakdown for a single order."""
        row_df = X_single[NUMERICAL_FEATURES + CATEGORICAL_FEATURES].iloc[:1]

        reg_vals, reg_base = self._compute_reg_shap(row_df)
        clf_vals, clf_base = self._compute_clf_shap(row_df)

        reg_contribs = [
            {
                "feature": f,
                "label": _prettify_feature_name(f),
                "impact_min": round(float(v), 2),
                "direction": "increases_delay" if v >= 0 else "reduces_delay",
            }
            for f, v in zip(self.reg_feature_names, reg_vals[0])
        ]
        reg_contribs.sort(key=lambda x: abs(x["impact_min"]), reverse=True)

        clf_contribs = [
            {
                "feature": f,
                "label": _prettify_feature_name(f),
                "impact_risk": round(float(v), 4),
                "direction": "increases_risk" if v >= 0 else "reduces_risk",
            }
            for f, v in zip(self.clf_feature_names, clf_vals[0])
        ]
        clf_contribs.sort(key=lambda x: abs(x["impact_risk"]), reverse=True)

        top_delay_up = [c for c in reg_contribs if c["impact_min"] > 0.25][:3]
        top_delay_down = [c for c in reg_contribs if c["impact_min"] < -0.25][:2]
        top_risk_up = [c for c in clf_contribs if c["impact_risk"] > 0.005][:3]

        delay_parts = [f"{c['label']} ({c['impact_min']:+.1f}m)" for c in top_delay_up]
        risk_parts = [f"{c['label']}" for c in top_risk_up]
        narrative = (
            f"Delivery time baseline ({reg_base:.1f}m) is primarily shifted upward by "
            + (", ".join(delay_parts) if delay_parts else "nominal transit factors")
            + (f", partially offset by {', '.join(c['label'] + ' (' + str(c['impact_min']) + 'm)' for c in top_delay_down)}." if top_delay_down else ".")
        )
        if risk_parts:
            narrative += f" Dissatisfaction risk is driven most by {', '.join(risk_parts)}."

        return {
            "method": "SHAP TreeExplainer",
            "delivery_base_min": round(reg_base, 2),
            "delivery_contributions": reg_contribs[:8],
            "dissatisfaction_base_prob": round(clf_base, 4),
            "dissatisfaction_contributions": clf_contribs[:8],
            "top_delay_increasers": top_delay_up,
            "top_delay_reducers": top_delay_down,
            "top_risk_increasers": top_risk_up,
            "narrative": narrative,
        }
