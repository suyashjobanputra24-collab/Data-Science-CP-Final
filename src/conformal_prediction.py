"""
Conformal Prediction Module
Provides mathematically grounded, distribution-free prediction intervals with finite-sample
coverage guarantees for delivery time forecasting.

Theoretical Basis:
Under the assumption of exchangeability of calibration and test data:
For any significance level alpha in (0, 1), the conformal prediction interval
guarantees: P( Y_{n+1} in C(X_{n+1}) ) >= 1 - alpha.
"""

from typing import Tuple, Dict, Any, Optional
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator


class ConformalPredictor:
    """
    Split Conformal Predictor for regression models.
    Computes absolute residual nonconformity scores on a held-out calibration set
    to construct exact finite-sample coverage intervals [lower_bound, upper_bound].
    """

    def __init__(self, base_estimator: Any, confidence_level: float = 0.90):
        """
        Args:
            base_estimator: Fitted scikit-learn regressor or pipeline.
            confidence_level: Nominal coverage target (1 - alpha), e.g. 0.90 for 90%.
        """
        self.base_estimator = base_estimator
        self.confidence_level = confidence_level
        self.alpha = 1.0 - confidence_level
        self.quantile_residual: Optional[float] = None
        self.calibration_scores: Optional[np.ndarray] = None
        self.n_cal: int = 0

    def calibrate(self, X_cal: pd.DataFrame, y_cal: pd.Series) -> "ConformalPredictor":
        """
        Calibrate the prediction interval using held-out calibration data.

        Nonconformity score: s_i = |y_i - \\hat{y}_i|
        Quantile level with finite-sample correction:
        q_level = ceil((n_cal + 1) * (1 - alpha)) / n_cal
        """
        y_cal_arr = np.asarray(y_cal).ravel()
        y_cal_pred = self.base_estimator.predict(X_cal).ravel()

        # Absolute residual nonconformity scores
        self.calibration_scores = np.abs(y_cal_arr - y_cal_pred)
        self.n_cal = len(self.calibration_scores)

        # Finite-sample correction factor
        q_level = np.ceil((self.n_cal + 1) * (1.0 - self.alpha)) / self.n_cal
        q_level = float(np.clip(q_level, 0.0, 1.0))

        # Empirical quantile with linear interpolation
        self.quantile_residual = float(np.quantile(self.calibration_scores, q_level, method="higher"))
        return self

    def predict_interval(
        self, X: pd.DataFrame, min_bound: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate point predictions alongside lower and upper conformal bounds.

        Args:
            X: Feature DataFrame.
            min_bound: Minimum physically plausible value (e.g. 0 or 10 min).

        Returns:
            Tuple of (point_predictions, lower_bounds, upper_bounds).
        """
        if self.quantile_residual is None:
            raise ValueError("ConformalPredictor has not been calibrated. Call calibrate() first.")

        y_pred = self.base_estimator.predict(X).ravel()
        lower_bound = np.maximum(min_bound, y_pred - self.quantile_residual)
        upper_bound = y_pred + self.quantile_residual

        return y_pred, lower_bound, upper_bound

    def evaluate(
        self, X_test: pd.DataFrame, y_test: pd.Series
    ) -> Dict[str, float]:
        """
        Evaluate empirical coverage and average interval width on a held-out test set.

        Returns:
            Dictionary containing nominal_coverage, empirical_coverage, and mean_width.
        """
        y_test_arr = np.asarray(y_test).ravel()
        y_pred, lower, upper = self.predict_interval(X_test)

        # In-interval indicator
        covered = (y_test_arr >= lower) & (y_test_arr <= upper)
        empirical_coverage = float(np.mean(covered))
        widths = upper - lower
        mean_width = float(np.mean(widths))
        median_width = float(np.median(widths))

        return {
            "nominal_coverage": float(self.confidence_level),
            "empirical_coverage": round(empirical_coverage, 4),
            "coverage_gap": round(empirical_coverage - self.confidence_level, 4),
            "mean_interval_width_min": round(mean_width, 2),
            "median_interval_width_min": round(median_width, 2),
            "conformal_margin_q_min": round(float(self.quantile_residual), 2),
            "calibration_samples": int(self.n_cal),
            "test_samples": int(len(y_test_arr)),
        }
