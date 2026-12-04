"""
Advanced Model Comparison, Validation & Experimental Benchmarking Module
Runs reproducible cross-model evaluations for:
1. Delivery Time Regression (Linear, Ridge, ElasticNet, RandomForest, HistGradientBoosting)
2. Customer Satisfaction Classification (LogisticRegression, Standard RF, Balanced RF, HistGradientBoosting, CalibratedClassifier)
3. Split Conformal Prediction Interval validation (Coverage, Width, Finite-sample verification)
4. Decision Priority Queue Evaluation (Precision@K, Recall@K, Lift)
5. Component Ablation Studies & Segment-level error analysis
6. Dynamic JSON export for frontend dashboard synchronization
"""

import json
from pathlib import Path
from typing import Dict, Any, List, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge, ElasticNet, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    median_absolute_error,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    brier_score_loss,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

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
    CHARTS_DIR,
    MODEL_METRICS_PATH,
    MODEL_OUTPUTS_JSON_PATH,
    SAMPLE_DATA_JSON_PATH,
    FEATURE_IMPORTANCE_PATH,
    ensure_directories,
)
from src.conformal_prediction import ConformalPredictor
from src.risk_intelligence import DeliveryRiskIntelligenceEngine


def build_preprocessors() -> Tuple[ColumnTransformer, ColumnTransformer]:
    """
    Construct preprocessing ColumnTransformers for regression and classification.
    """
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore")),
    ])

    reg_preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERICAL_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ]
    )

    clf_preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERICAL_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ]
    )

    return reg_preprocessor, clf_preprocessor


def run_comprehensive_benchmarking(
    df: pd.DataFrame, verbose: bool = True
) -> Dict[str, Any]:
    """
    Execute end-to-end multi-model benchmarking, uncertainty quantification,
    ablation studies, and export dynamic dashboard payloads.
    """
    ensure_directories()
    results: Dict[str, Any] = {}

    if verbose:
        print("\n" + "=" * 70)
        print("   ADVANCED MULTI-MODEL EXPERIMENTATION & UNCERTAINTY BENCHMARK")
        print("=" * 70)

    # =========================================================================
    # PART 1: DELIVERY TIME REGRESSION BENCHMARKING
    # =========================================================================
    reg_df = df.dropna(subset=[REGRESSION_TARGET]).copy()
    X_reg = reg_df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]
    y_reg = reg_df[REGRESSION_TARGET]

    # Split into 80% train+cal and 20% held-out test
    X_train_full, X_test_reg, y_train_full, y_test_reg = train_test_split(
        X_reg, y_reg, test_size=TEST_SPLIT_SIZE, random_state=RANDOM_SEED
    )

    # Sub-split train_full into proper train (80% of train) and calibration (20% of train)
    X_train_reg, X_cal_reg, y_train_reg, y_cal_reg = train_test_split(
        X_train_full, y_train_full, test_size=CALIBRATION_SPLIT_SIZE, random_state=RANDOM_SEED
    )

    if verbose:
        print(f"[*] Regression Splits: Train={len(X_train_reg):,} | Cal={len(X_cal_reg):,} | Held-out Test={len(X_test_reg):,}")

    regression_candidates = {
        "Multiple Linear Regression": LinearRegression(),
        "Ridge Regression (alpha=1.0)": Ridge(alpha=1.0, random_state=RANDOM_SEED),
        "ElasticNet (alpha=0.1)": ElasticNet(alpha=0.1, l1_ratio=0.5, random_state=RANDOM_SEED),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=100, max_depth=12, random_state=RANDOM_SEED, n_jobs=-1),
        "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=100, max_depth=6, random_state=RANDOM_SEED),
    }

    reg_metrics_table = []
    fitted_reg_pipelines = {}
    test_preds_reg = {}

    for name, model in regression_candidates.items():
        _, reg_prep = build_preprocessors()
        pipe = Pipeline([
            ("preprocessor", reg_prep),
            ("model", model),
        ])
        # Fit strictly on proper training set (zero data leakage)
        pipe.fit(X_train_reg, y_train_reg)
        fitted_reg_pipelines[name] = pipe

        # Evaluate on held-out test set
        preds = pipe.predict(X_test_reg)
        test_preds_reg[name] = preds

        mae = float(mean_absolute_error(y_test_reg, preds))
        rmse = float(np.sqrt(mean_squared_error(y_test_reg, preds)))
        r2 = float(r2_score(y_test_reg, preds))
        medae = float(median_absolute_error(y_test_reg, preds))
        max_err = float(np.max(np.abs(y_test_reg - preds)))
        mape = float(np.mean(np.abs((y_test_reg - preds) / y_test_reg)) * 100.0)

        reg_metrics_table.append({
            "Model": name,
            "MAE (min)": round(mae, 2),
            "RMSE (min)": round(rmse, 2),
            "R² Score": round(r2, 4),
            "Median AE (min)": round(medae, 2),
            "Max Error (min)": round(max_err, 2),
            "MAPE (%)": round(mape, 2),
        })

    reg_summary_df = pd.DataFrame(reg_metrics_table).sort_values(by="RMSE (min)")
    results["regression_comparison"] = reg_summary_df.to_dict(orient="records")

    if verbose:
        print("\n--- Delivery Time Regression Benchmark (Held-Out Test Set) ---")
        print(reg_summary_df.to_string(index=False))

    # Select best regression model based on RMSE
    best_reg_name = reg_summary_df.iloc[0]["Model"]
    best_reg_pipeline = fitted_reg_pipelines[best_reg_name]

    # Calibrate Conformal Predictor on held-out calibration set
    conformal = ConformalPredictor(best_reg_pipeline, confidence_level=CONFORMAL_CONFIDENCE_LEVEL)
    conformal.calibrate(X_cal_reg, y_cal_reg)
    conformal_eval = conformal.evaluate(X_test_reg, y_test_reg)
    results["conformal_evaluation"] = conformal_eval

    # Compute residual std on calibration set for continuous delay probability calculation
    cal_residuals = y_cal_reg.values - best_reg_pipeline.predict(X_cal_reg)
    cal_residual_std = float(np.std(cal_residuals))
    results["calibration_residual_std"] = round(cal_residual_std, 2)

    if verbose:
        print(f"\n[+] Selected Best Regressor: '{best_reg_name}'")
        print("--- Conformal Prediction Uncertainty Validation (Nominal 90%) ---")
        print(f"  • Nominal Coverage Target:  {conformal_eval['nominal_coverage']*100:.1f}%")
        print(f"  • Empirical Test Coverage:  {conformal_eval['empirical_coverage']*100:.2f}% (Coverage gap: {conformal_eval['coverage_gap']*100:+.2f}%)")
        print(f"  • Conformal Margin (q_90):  ±{conformal_eval['conformal_margin_q_min']:.2f} minutes")
        print(f"  • Mean Interval Width:      {conformal_eval['mean_interval_width_min']:.2f} minutes")

    # =========================================================================
    # PART 2: CUSTOMER SATISFACTION CLASSIFICATION BENCHMARKING
    # =========================================================================
    clf_df = df.dropna(subset=[CLASSIFICATION_TARGET]).copy()
    X_clf = clf_df[NUMERICAL_FEATURES + CATEGORICAL_FEATURES]
    y_clf = clf_df[CLASSIFICATION_TARGET].astype(str)

    # Stratified train/test split (80/20)
    X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
        X_clf, y_clf, test_size=TEST_SPLIT_SIZE, random_state=RANDOM_SEED, stratify=y_clf
    )

    if verbose:
        print(f"\n[*] Classification Splits: Train={len(X_train_clf):,} | Held-out Test={len(X_test_clf):,} (Stratified)")

    classification_candidates = {
        "Logistic Regression (Balanced)": LogisticRegression(class_weight="balanced", max_iter=1000, random_state=RANDOM_SEED),
        "Random Forest (Baseline Default)": RandomForestClassifier(n_estimators=100, max_depth=12, random_state=RANDOM_SEED, n_jobs=-1),
        "Random Forest (Cost-Sensitive Balanced)": RandomForestClassifier(n_estimators=100, max_depth=12, class_weight="balanced_subsample", random_state=RANDOM_SEED, n_jobs=-1),
        "HistGradientBoosting (Balanced)": HistGradientBoostingClassifier(max_iter=100, max_depth=6, class_weight="balanced", random_state=RANDOM_SEED),
    }

    clf_metrics_table = []
    fitted_clf_pipelines = {}
    test_probas_clf = {}

    # Target class for risk is 'Not Satisfied'
    neg_class = "Not Satisfied"
    y_test_binary = (y_test_clf == neg_class).astype(int)

    for name, model in classification_candidates.items():
        reg_prep, _ = build_preprocessors()
        pipe = Pipeline([
            ("preprocessor", reg_prep),
            ("model", model),
        ])
        pipe.fit(X_train_clf, y_train_clf)
        fitted_clf_pipelines[name] = pipe

        preds = pipe.predict(X_test_clf)
        probas = pipe.predict_proba(X_test_clf)
        classes_list = list(pipe.classes_)
        neg_idx = classes_list.index(neg_class)
        neg_probas = probas[:, neg_idx]
        test_probas_clf[name] = neg_probas

        acc = float(accuracy_score(y_test_clf, preds))
        rec_neg = float(recall_score(y_test_clf, preds, pos_label=neg_class, zero_division=0))
        prec_neg = float(precision_score(y_test_clf, preds, pos_label=neg_class, zero_division=0))
        f1_neg = float(f1_score(y_test_clf, preds, pos_label=neg_class, zero_division=0))
        macro_f1 = float(f1_score(y_test_clf, preds, average="macro", zero_division=0))
        roc_auc = float(roc_auc_score(y_test_binary, neg_probas))
        brier = float(brier_score_loss(y_test_binary, neg_probas))

        clf_metrics_table.append({
            "Model": name,
            "Accuracy": round(acc, 4),
            "Recall (Dissatisfied)": round(rec_neg, 4),
            "Precision (Dissatisfied)": round(prec_neg, 4),
            "F1 (Dissatisfied)": round(f1_neg, 4),
            "Macro F1": round(macro_f1, 4),
            "ROC-AUC": round(roc_auc, 4),
            "Brier Score": round(brier, 4),
        })

    # Calibrated Classifier: Take best cost-sensitive RF and calibrate probabilities
    best_raw_clf = fitted_clf_pipelines["Random Forest (Cost-Sensitive Balanced)"]
    calibrated_clf = CalibratedClassifierCV(
        estimator=best_raw_clf, method="sigmoid", cv=3
    )
    calibrated_clf.fit(X_train_clf, y_train_clf)
    fitted_clf_pipelines["Calibrated Balanced Random Forest"] = calibrated_clf

    cal_preds = calibrated_clf.predict(X_test_clf)
    cal_probas = calibrated_clf.predict_proba(X_test_clf)
    cal_neg_idx = list(calibrated_clf.classes_).index(neg_class)
    cal_neg_probas = cal_probas[:, cal_neg_idx]

    cal_acc = float(accuracy_score(y_test_clf, cal_preds))
    cal_rec_neg = float(recall_score(y_test_clf, cal_preds, pos_label=neg_class, zero_division=0))
    cal_prec_neg = float(precision_score(y_test_clf, cal_preds, pos_label=neg_class, zero_division=0))
    cal_f1_neg = float(f1_score(y_test_clf, cal_preds, pos_label=neg_class, zero_division=0))
    cal_macro_f1 = float(f1_score(y_test_clf, cal_preds, average="macro", zero_division=0))
    cal_roc_auc = float(roc_auc_score(y_test_binary, cal_neg_probas))
    cal_brier = float(brier_score_loss(y_test_binary, cal_neg_probas))

    clf_metrics_table.append({
        "Model": "Calibrated Balanced Random Forest (Proactive)",
        "Accuracy": round(cal_acc, 4),
        "Recall (Dissatisfied)": round(cal_rec_neg, 4),
        "Precision (Dissatisfied)": round(cal_prec_neg, 4),
        "F1 (Dissatisfied)": round(cal_f1_neg, 4),
        "Macro F1": round(cal_macro_f1, 4),
        "ROC-AUC": round(cal_roc_auc, 4),
        "Brier Score": round(cal_brier, 4),
    })

    clf_summary_df = pd.DataFrame(clf_metrics_table).sort_values(by="F1 (Dissatisfied)", ascending=False)
    results["classification_comparison"] = clf_summary_df.to_dict(orient="records")

    if verbose:
        print("\n--- Customer Satisfaction Classifier Benchmark (Held-Out Test Set) ---")
        print(clf_summary_df.to_string(index=False))

    # Selected classification engine: Calibrated Balanced Random Forest
    selected_clf = calibrated_clf

    # =========================================================================
    # PART 3: RISK INTELLIGENCE & PRIORITY QUEUE EVALUATION
    # =========================================================================
    risk_engine = DeliveryRiskIntelligenceEngine(
        regression_pipeline=best_reg_pipeline,
        conformal_predictor=conformal,
        satisfaction_classifier=selected_clf,
        sla_threshold_min=SLA_DELIVERY_THRESHOLD_MIN,
        residual_std=cal_residual_std,
    )

    # Align common test subset for simultaneous regression + classification evaluation
    common_test_indices = X_test_reg.index.intersection(X_test_clf.index)
    X_test_common = df.loc[common_test_indices, NUMERICAL_FEATURES + CATEGORICAL_FEATURES]
    y_test_common_deliv = df.loc[common_test_indices, REGRESSION_TARGET]
    y_test_common_sat = df.loc[common_test_indices, CLASSIFICATION_TARGET]

    queue_eval = risk_engine.evaluate_prioritization_queue(
        X_test=X_test_common,
        y_test_delivery=y_test_common_deliv,
        y_test_satisfaction=y_test_common_sat,
        top_k_pcts=[0.10, 0.20, 0.30],
    )
    results["prioritization_queue_evaluation"] = queue_eval

    if verbose:
        print("\n--- Prioritization Queue Decision Support Evaluation ---")
        print(f"Total Common Test Orders: {queue_eval['total_test_orders']} | Base Failure Rate: {queue_eval['baseline_failure_rate']*100:.1f}%")
        for k_name, k_info in queue_eval["cutoffs"].items():
            print(f"  • {k_name.upper():<8}: Precision@K = {k_info['precision_at_k']*100:.1f}% | Recall@K = {k_info['recall_at_k']*100:.1f}% | Lift = {k_info['operational_lift']}x")

    # =========================================================================
    # PART 4: COMPONENT ABLATION STUDY
    # =========================================================================
    ablation_results = []
    # Full Model
    full_top20 = queue_eval["cutoffs"]["top_20%"]["precision_at_k"]
    full_pr_auc = queue_eval.get("ranking_metrics", {}).get("pr_auc_failure", 0.0)
    ablation_results.append({
        "Configuration": "Full Multi-Factor Risk Priority (Delay + Dissat + Severity + Uncertainty)",
        "Weights (w_del, w_dis, w_sev, w_unc)": "(0.35, 0.35, 0.15, 0.15)",
        "Precision@20%": round(full_top20, 4),
        "PR-AUC": round(full_pr_auc, 4),
        "Operational Lift": round(queue_eval["cutoffs"]["top_20%"]["operational_lift"], 2),
    })

    # Ablation 1: Delay Risk Only
    delay_only_engine = DeliveryRiskIntelligenceEngine(
        best_reg_pipeline, conformal, selected_clf,
        risk_weights={"w_delay": 1.0, "w_dissat": 0.0, "w_severity": 0.0, "w_uncertainty": 0.0},
        residual_std=cal_residual_std,
    )
    abl1 = delay_only_engine.evaluate_prioritization_queue(X_test_common, y_test_common_deliv, y_test_common_sat, [0.20])
    ablation_results.append({
        "Configuration": "Ablation: Delay Probability Only",
        "Weights (w_del, w_dis, w_sev, w_unc)": "(1.00, 0.00, 0.00, 0.00)",
        "Precision@20%": round(abl1["cutoffs"]["top_20%"]["precision_at_k"], 4),
        "PR-AUC": round(abl1.get("ranking_metrics", {}).get("pr_auc_failure", 0.0), 4),
        "Operational Lift": round(abl1["cutoffs"]["top_20%"]["operational_lift"], 2),
    })

    # Ablation 2: Dissatisfaction Only
    dissat_only_engine = DeliveryRiskIntelligenceEngine(
        best_reg_pipeline, conformal, selected_clf,
        risk_weights={"w_delay": 0.0, "w_dissat": 1.0, "w_severity": 0.0, "w_uncertainty": 0.0},
        residual_std=cal_residual_std,
    )
    abl2 = dissat_only_engine.evaluate_prioritization_queue(X_test_common, y_test_common_deliv, y_test_common_sat, [0.20])
    ablation_results.append({
        "Configuration": "Ablation: Dissatisfaction Probability Only",
        "Weights (w_del, w_dis, w_sev, w_unc)": "(0.00, 1.00, 0.00, 0.00)",
        "Precision@20%": round(abl2["cutoffs"]["top_20%"]["precision_at_k"], 4),
        "PR-AUC": round(abl2.get("ranking_metrics", {}).get("pr_auc_failure", 0.0), 4),
        "Operational Lift": round(abl2["cutoffs"]["top_20%"]["operational_lift"], 2),
    })

    # Ablation 3: No Uncertainty Component
    no_unc_engine = DeliveryRiskIntelligenceEngine(
        best_reg_pipeline, conformal, selected_clf,
        risk_weights={"w_delay": 0.45, "w_dissat": 0.45, "w_severity": 0.10, "w_uncertainty": 0.00},
        residual_std=cal_residual_std,
    )
    abl3 = no_unc_engine.evaluate_prioritization_queue(X_test_common, y_test_common_deliv, y_test_common_sat, [0.20])
    ablation_results.append({
        "Configuration": "Ablation: Exclude Uncertainty (Conformal Width Removed)",
        "Weights (w_del, w_dis, w_sev, w_unc)": "(0.45, 0.45, 0.10, 0.00)",
        "Precision@20%": round(abl3["cutoffs"]["top_20%"]["precision_at_k"], 4),
        "PR-AUC": round(abl3.get("ranking_metrics", {}).get("pr_auc_failure", 0.0), 4),
        "Operational Lift": round(abl3["cutoffs"]["top_20%"]["operational_lift"], 2),
    })

    results["ablation_study"] = ablation_results
    if verbose:
        print("\n--- Component Ablation Study (Precision@20% of High-Risk Queue) ---")
        print(pd.DataFrame(ablation_results).to_string(index=False))

    # =========================================================================
    # PART 5: SEGMENT-LEVEL ERROR & CONFORMAL COVERAGE ANALYSIS
    # =========================================================================
    test_eval_df = X_test_reg.copy()
    test_eval_df["actual"] = y_test_reg.values
    test_eval_df["pred"] = best_reg_pipeline.predict(X_test_reg)
    test_eval_df["error"] = np.abs(test_eval_df["actual"] - test_eval_df["pred"])
    _, test_eval_df["lower"], test_eval_df["upper"] = conformal.predict_interval(X_test_reg)
    test_eval_df["covered"] = (test_eval_df["actual"] >= test_eval_df["lower"]) & (test_eval_df["actual"] <= test_eval_df["upper"])

    segment_traffic = test_eval_df.groupby("traffic").agg(
        Order_Count=("actual", "count"),
        MAE=("error", "mean"),
        Empirical_Coverage=("covered", lambda x: round(float(x.mean() * 100), 1)),
        Avg_Interval_Width=("upper", lambda u: round(float((u - test_eval_df.loc[u.index, "lower"]).mean()), 1)),
    ).reset_index()
    results["segment_analysis_traffic"] = segment_traffic.to_dict(orient="records")

    segment_weather = test_eval_df.groupby("weather").agg(
        Order_Count=("actual", "count"),
        MAE=("error", "mean"),
        Empirical_Coverage=("covered", lambda x: round(float(x.mean() * 100), 1)),
        Avg_Interval_Width=("upper", lambda u: round(float((u - test_eval_df.loc[u.index, "lower"]).mean()), 1)),
    ).reset_index()
    results["segment_analysis_weather"] = segment_weather.to_dict(orient="records")

    if verbose:
        print("\n--- Segment Error Analysis by Traffic Level ---")
        print(segment_traffic.to_string(index=False))

    # =========================================================================
    # PART 6: VISUALIZATION GENERATION
    # =========================================================================
    # Chart A: Regression Models Comparison
    p_reg = CHARTS_DIR / "model_comparison_regression.png"
    plt.figure(figsize=(9, 5))
    x_pos = np.arange(len(reg_summary_df))
    plt.bar(x_pos - 0.2, reg_summary_df["MAE (min)"], width=0.4, label="MAE (minutes)", color="#3b82f6")
    plt.bar(x_pos + 0.2, reg_summary_df["RMSE (min)"], width=0.4, label="RMSE (minutes)", color="#10b981")
    plt.xticks(x_pos, [m.split()[0] for m in reg_summary_df["Model"]], rotation=15, fontsize=10)
    plt.ylabel("Error in Minutes (Lower is Better)", fontsize=11)
    plt.title("Regression Model Comparison on Held-Out Test Set", fontsize=12, fontweight="bold")
    plt.legend()
    plt.tight_layout()
    plt.savefig(p_reg, dpi=300)
    plt.close()

    # Chart B: Classification Models Comparison
    p_clf = CHARTS_DIR / "model_comparison_classification.png"
    plt.figure(figsize=(10, 5))
    clf_plot_df = clf_summary_df.sort_values(by="Recall (Dissatisfied)", ascending=True)
    plt.barh(clf_plot_df["Model"], clf_plot_df["Recall (Dissatisfied)"], color="#ef4444", alpha=0.85, label="Recall (Dissatisfied)")
    plt.plot(clf_plot_df["Accuracy"], clf_plot_df["Model"], "o", color="#3b82f6", markersize=8, label="Overall Accuracy")
    plt.axvline(0.50, color="gray", linestyle="--", alpha=0.7)
    plt.xlabel("Metric Score (0.0 to 1.0)", fontsize=11)
    plt.title("Satisfaction Classifiers: Addressing the Minority Class Blind Spot", fontsize=12, fontweight="bold")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(p_clf, dpi=300)
    plt.close()

    # Chart C: Conformal Prediction Intervals on Sample Test Orders
    p_conf = CHARTS_DIR / "conformal_coverage_intervals.png"
    plt.figure(figsize=(11, 5.5))
    sample_sub = test_eval_df.iloc[:40].reset_index(drop=True)
    indices = np.arange(len(sample_sub))
    plt.errorbar(
        indices,
        sample_sub["pred"],
        yerr=[sample_sub["pred"] - sample_sub["lower"], sample_sub["upper"] - sample_sub["pred"]],
        fmt="o",
        color="#3b82f6",
        ecolor="#93c5fd",
        elinewidth=2,
        capsize=3,
        label="Predicted ± Conformal Interval (90% Conf)",
    )
    plt.scatter(
        indices,
        sample_sub["actual"],
        color="#ef4444",
        marker="x",
        s=50,
        zorder=5,
        label="Actual Delivery Time (Ground Truth)",
    )
    plt.axhline(SLA_DELIVERY_THRESHOLD_MIN, color="#f59e0b", linestyle="--", linewidth=1.5, label=f"SLA Target ({SLA_DELIVERY_THRESHOLD_MIN:.0f}m)")
    plt.xlabel("Test Order Sample Index", fontsize=11)
    plt.ylabel("Delivery Time (minutes)", fontsize=11)
    plt.title(f"Conformal Prediction Intervals (Empirical Coverage: {conformal_eval['empirical_coverage']*100:.1f}%)", fontsize=12, fontweight="bold")
    plt.legend(loc="upper left", frameon=True)
    plt.tight_layout()
    plt.savefig(p_conf, dpi=300)
    plt.close()

    # =========================================================================
    # PART 7: DYNAMIC PAYLOAD EXPORT FOR DASHBOARD
    # =========================================================================
    # Extract linear model coefficients or gradient boosting feature importances
    if hasattr(best_reg_pipeline.named_steps["model"], "coef_"):
        coef_vals = best_reg_pipeline.named_steps["model"].coef_
    else:
        # Use baseline linear regression coefficients for transparency
        coef_vals = fitted_reg_pipelines["Multiple Linear Regression"].named_steps["model"].coef_

    prep = fitted_reg_pipelines["Multiple Linear Regression"].named_steps["preprocessor"]
    cat_enc = prep.named_transformers_["cat"].named_steps["encoder"]
    cat_cols_out = list(cat_enc.get_feature_names_out(CATEGORICAL_FEATURES))
    all_reg_feature_names = NUMERICAL_FEATURES + cat_cols_out

    # Generate 100 assessed test sample orders with full risk intelligence scores for dashboard table
    assessed_samples = risk_engine.batch_assess(
        df.iloc[:100][NUMERICAL_FEATURES + CATEGORICAL_FEATURES].copy()
    )
    # Add order_id, actual_delivery_min, customer_rating, satisfaction from df
    assessed_samples["order_id"] = df.iloc[:100]["order_id"].values
    assessed_samples["actual_delivery_min"] = df.iloc[:100]["actual_delivery_min"].values
    assessed_samples["customer_rating"] = df.iloc[:100]["customer_rating"].values
    assessed_samples["satisfaction"] = df.iloc[:100]["satisfaction"].values

    sample_orders_list = assessed_samples.to_dict(orient="records")
    # Clean NaN for JSON compatibility
    for row in sample_orders_list:
        for k, v in row.items():
            if pd.isna(v):
                row[k] = None

    # Save to sample_data.json
    with open(SAMPLE_DATA_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(sample_orders_list, f, indent=2)

    # Compile comprehensive model_outputs.json
    dashboard_payload = {
        "metadata": {
            "title": "Food Delivery Time Prediction & Risk Intelligence",
            "provenance": "Mathematically modeled synthetic prototype dataset (5,500 records)",
            "random_seed": RANDOM_SEED,
            "sla_threshold_min": SLA_DELIVERY_THRESHOLD_MIN,
            "conformal_confidence_level": CONFORMAL_CONFIDENCE_LEVEL,
        },
        "dataset_summary": {
            "total_records": len(df),
            "clean_records": len(df),
            "unrated_records": int(df["customer_rating"].isnull().sum()),
            "rated_records": int(df["customer_rating"].notnull().sum()),
            "mean_delivery_time": round(float(df["actual_delivery_min"].mean()), 1),
            "median_delivery_time": round(float(df["actual_delivery_min"].median()), 1),
            "satisfied_pct": round(float((df["satisfaction"] == "Satisfied").mean() * 100), 1),
        },
        "regression_comparison": results["regression_comparison"],
        "classification_comparison": results["classification_comparison"],
        "best_models": {
            "regression": best_reg_name,
            "classification": "Calibrated Balanced Random Forest",
        },
        "conformal_metrics": conformal_eval,
        "priority_queue": queue_eval,
        "ablation_study": ablation_results,
        "segment_traffic": results["segment_analysis_traffic"],
        "segment_weather": results["segment_analysis_weather"],
        "linear_coefficients": [
            {"feature": f, "coefficient": round(float(c), 4)}
            for f, c in zip(all_reg_feature_names, coef_vals)
        ],
        "sample_orders": sample_orders_list[:50],
    }

    with open(MODEL_OUTPUTS_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(dashboard_payload, f, indent=2)

    # Append to outputs/model_metrics.txt
    metrics_export_text = (
        "\n" + "=" * 65 + "\n"
        " MULTI-MODEL EXPERIMENTAL BENCHMARK SUMMARY\n"
        "=" * 65 + "\n\n"
        "1. DELIVERY TIME REGRESSION BENCHMARK:\n"
        + reg_summary_df.to_string(index=False) + "\n\n"
        "2. CUSTOMER SATISFACTION CLASSIFICATION BENCHMARK:\n"
        + clf_summary_df.to_string(index=False) + "\n\n"
        "3. SPLIT CONFORMAL PREDICTION (90% Nominal Guarantee):\n"
        f"  • Empirical Coverage: {conformal_eval['empirical_coverage']*100:.2f}%\n"
        f"  • Conformal Margin:   ±{conformal_eval['conformal_margin_q_min']:.2f} minutes\n"
        f"  • Mean Width:         {conformal_eval['mean_interval_width_min']:.2f} minutes\n\n"
        "4. PRIORITIZATION QUEUE PERFORMANCE:\n"
        f"  • Top 10% Queue Precision: {queue_eval['cutoffs']['top_10%']['precision_at_k']*100:.1f}% (Lift: {queue_eval['cutoffs']['top_10%']['operational_lift']}x)\n"
        f"  • Top 20% Queue Precision: {queue_eval['cutoffs']['top_20%']['precision_at_k']*100:.1f}% (Lift: {queue_eval['cutoffs']['top_20%']['operational_lift']}x)\n"
        "=" * 65 + "\n"
    )

    with open(MODEL_METRICS_PATH, "a", encoding="utf-8") as f:
        f.write(metrics_export_text)

    if verbose:
        print(f"\n[+] Dynamic model outputs saved to: {MODEL_OUTPUTS_JSON_PATH.resolve()}")
        print(f"[+] Multi-model benchmark charts saved to: {CHARTS_DIR.resolve()}")
        print("=" * 70 + "\n")

    return dashboard_payload
