"""
Customer Satisfaction Prediction — Random Forest Classification Module
Builds an end-to-end scikit-learn pipeline to predict customer satisfaction.
Guarantees zero data leakage by strictly excluding post-order variables (actual_delivery_min, customer_rating).
Generates confusion matrix, feature importance plots, and comprehensive evaluation metrics.
"""

from pathlib import Path
from typing import Dict, Any, Tuple
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_loader import (
    CHARTS_DIR,
    FEATURE_IMPORTANCE_PATH,
    MODEL_METRICS_PATH,
    ensure_directories_exist,
)


def build_satisfaction_pipeline() -> Tuple[Pipeline, list, list]:
    """
    Construct a scikit-learn Pipeline with ColumnTransformer and RandomForestClassifier.
    
    CRITICAL ARCHITECTURAL SAFEGUARD:
    Features strictly restricted to pre-dispatch / dispatched-time observable data.
    Post-delivery variables (`actual_delivery_min` and `customer_rating`) are excluded
    to prevent target leakage.
    """
    numerical_features = [
        "distance_km",
        "preparation_time_min",
        "hour",
        "number_of_items",
        "order_value",
        "estimated_delivery_min",
        "restaurant_rating",
        "courier_rating",
    ]

    categorical_features = [
        "traffic",
        "weather",
    ]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(drop="first", handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numerical_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    rf_pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(n_estimators=100, max_depth=12, random_state=42, n_jobs=-1)),
    ])

    return rf_pipeline, numerical_features, categorical_features


def train_and_evaluate_satisfaction_classifier(
    df: pd.DataFrame,
    test_size: float = 0.20,
    random_state: int = 42,
    verbose: bool = True,
) -> Dict[str, Any]:
    """
    Train and evaluate the Random Forest customer satisfaction classifier.

    Args:
        df: Cleaned dataset.
        test_size: Proportion of test records (default 20%).
        random_state: Random seed for exact reproducibility.
        verbose: If True, print detailed results to terminal.

    Returns:
        Dictionary of classification metrics, feature importances, and chart paths.
    """
    ensure_directories_exist()
    pipeline, num_cols, cat_cols = build_satisfaction_pipeline()
    feature_cols = num_cols + cat_cols
    target_col = "satisfaction"

    # Step 1: Filter out unrated/unlabeled orders (deliberately not imputed)
    valid_df = df.dropna(subset=[target_col]).copy()
    unrated_excluded = len(df) - len(valid_df)

    X = valid_df[feature_cols]
    y = valid_df[target_col].astype(str)

    # Step 2: Stratified Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    # Step 3: Fit Pipeline strictly on training data
    pipeline.fit(X_train, y_train)

    # Step 4: Predict on held-out test data
    y_pred = pipeline.predict(X_test)

    # Step 5: Calculate evaluation metrics
    classes = sorted(list(y.unique()))  # ['Not Satisfied', 'Satisfied']
    pos_label = "Satisfied" if "Satisfied" in classes else classes[0]

    acc = accuracy_score(y_test, y_pred)
    prec_binary = precision_score(y_test, y_pred, pos_label=pos_label, zero_division=0)
    rec_binary = recall_score(y_test, y_pred, pos_label=pos_label, zero_division=0)
    f1_binary = f1_score(y_test, y_pred, pos_label=pos_label, zero_division=0)

    f1_macro = f1_score(y_test, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0)
    clf_report_str = classification_report(y_test, y_pred, digits=4)
    conf_mat = confusion_matrix(y_test, y_pred, labels=classes)

    # Step 6: Extract Feature Importances
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    cat_encoder = preprocessor.named_transformers_["cat"].named_steps["encoder"]
    cat_feature_names = list(cat_encoder.get_feature_names_out(cat_cols))
    all_feature_names = num_cols + cat_feature_names

    importances = classifier.feature_importances_
    feat_imp_df = pd.DataFrame({
        "Feature": all_feature_names,
        "Importance": importances,
    }).sort_values(by="Importance", ascending=False).reset_index(drop=True)

    # Save feature importances to CSV
    feat_imp_df.to_csv(FEATURE_IMPORTANCE_PATH, index=False)

    # Step 7: Save Confusion Matrix Chart
    cm_path = CHARTS_DIR / "confusion_matrix.png"
    plt.figure(figsize=(7, 5.5))
    sns.heatmap(
        conf_mat,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=classes,
        yticklabels=classes,
        cbar=False,
        annot_kws={"size": 14, "weight": "bold"},
    )
    plt.title("Confusion Matrix — Customer Satisfaction Classifier", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Predicted Label", fontsize=12)
    plt.ylabel("Ground Truth Label", fontsize=12)
    plt.savefig(cm_path, dpi=300, bbox_inches="tight")
    plt.close()

    # Step 8: Save Feature Importance Bar Chart
    feat_path = CHARTS_DIR / "feature_importance.png"
    plt.figure(figsize=(9, 5.5))
    top_feats = feat_imp_df.head(10).iloc[::-1]  # Top 10 reversed for horizontal bar
    colors = sns.color_palette("viridis", len(top_feats))
    bars = plt.barh(top_feats["Feature"], top_feats["Importance"], color=colors, edgecolor="black")
    plt.title("Top 10 Feature Importances (Random Forest)", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Relative Gini Importance", fontsize=12)
    for bar in bars:
        w = bar.get_width()
        plt.text(w + 0.003, bar.get_y() + bar.get_height() / 2.0, f"{w:.3f}", ha="left", va="center", fontsize=10)
    plt.xlim(0, max(feat_imp_df["Importance"]) * 1.15)
    plt.savefig(feat_path, dpi=300, bbox_inches="tight")
    plt.close()

    # Append metrics to outputs/model_metrics.txt
    metrics_text = (
        "\n==========================================================\n"
        " MODEL EVALUATION METRICS: RANDOM FOREST CLASSIFIER\n"
        " Target Variable: satisfaction ('Satisfied' vs 'Not Satisfied')\n"
        " (Evaluated strictly on held-out stratified 20% test set)\n"
        "==========================================================\n"
        f"Total Records in Dataset:      {len(df):,}\n"
        f"Unrated Orders (Excluded):     {unrated_excluded:,} ({unrated_excluded/len(df)*100:.1f}%)\n"
        f"Training Records (Stratified): {len(X_train):,}\n"
        f"Testing Records (Held-out):    {len(X_test):,}\n"
        f"Accuracy:                      {acc:.4f} ({acc*100:.2f}%)\n"
        f"Precision (Class: {pos_label}): {prec_binary:.4f}\n"
        f"Recall (Class: {pos_label}):    {rec_binary:.4f}\n"
        f"F1-Score (Class: {pos_label}):  {f1_binary:.4f}\n"
        f"Macro F1-Score:                {f1_macro:.4f}\n"
        f"Weighted F1-Score:             {f1_weighted:.4f}\n\n"
        "Classification Report:\n"
        f"{clf_report_str}\n"
        "Confusion Matrix:\n"
        f"Labels: {classes}\n"
        f"{conf_mat}\n"
        "==========================================================\n"
    )

    with open(MODEL_METRICS_PATH, "a", encoding="utf-8") as f:
        f.write(metrics_text)

    # Terminal output
    if verbose:
        print("\n" + "=" * 68)
        print("     RANDOM FOREST CLASSIFICATION: CUSTOMER SATISFACTION")
        print("=" * 68)
        print(f"[*] Training Sample: {len(X_train):,} orders | Held-Out Test Sample: {len(X_test):,} orders")
        print(f"[*] Excluded {unrated_excluded:,} unrated records to maintain ground-truth integrity.")
        print(f"[*] Leakage Prevention: Excluded actual_delivery_min & customer_rating.\n")

        print("--- Classification Evaluation Metrics (Held-Out Test Set) ---")
        print(f"  • Overall Accuracy:         {acc:.4f} ({acc*100:.2f}%)")
        print(f"  • Precision ({pos_label}):  {prec_binary:.4f}")
        print(f"  • Recall ({pos_label}):     {rec_binary:.4f}")
        print(f"  • F1-Score ({pos_label}):   {f1_binary:.4f}")
        print(f"  • Macro F1-Score:           {f1_macro:.4f}")
        print(f"  • Weighted F1-Score:        {f1_weighted:.4f}")

        print("\nDetailed Classification Report:")
        print(clf_report_str)

        print("Confusion Matrix:")
        cm_df = pd.DataFrame(conf_mat, index=[f"Actual {c}" for c in classes], columns=[f"Pred {c}" for c in classes])
        print(cm_df.to_string())

        print("\n--- Top 6 Influential Factors (Gini Feature Importance) ---")
        top_6 = feat_imp_df.head(6)
        print(top_6.to_string(index=False))
        top_factor = feat_imp_df.iloc[0]["Feature"]
        second_factor = feat_imp_df.iloc[1]["Feature"]
        print(f"\n  -> Insight: '{top_factor}' and '{second_factor}' are the most decisive factors")
        print("     governing customer satisfaction prior to physical delivery completion.")

        print(f"\n[+] Feature importances saved to: {FEATURE_IMPORTANCE_PATH.resolve()}")
        print(f"[+] Confusion matrix plot saved to: {cm_path.resolve()}")
        print(f"[+] Feature importance plot saved to: {feat_path.resolve()}")
        print(f"[+] Classification metrics appended to: {MODEL_METRICS_PATH.resolve()}")
        print("=" * 68 + "\n")

    return {
        "pipeline": pipeline,
        "accuracy": acc,
        "precision": prec_binary,
        "recall": rec_binary,
        "f1": f1_binary,
        "confusion_matrix": conf_mat,
        "feature_importances": feat_imp_df,
        "saved_charts": [cm_path, feat_path],
    }


if __name__ == "__main__":
    from src.data_loader import load_cleaned_data
    df = load_cleaned_data()
    train_and_evaluate_satisfaction_classifier(df)
