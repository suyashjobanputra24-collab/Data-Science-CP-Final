"""
Food Delivery Time and Customer Satisfaction Analytics
Main Application Entry Point and Interactive Terminal Menu Interface.
"""

import sys
import argparse
from pathlib import Path

# Ensure UTF-8 output encoding on Windows terminals to prevent CP1252 charmap errors
if sys.platform.startswith("win"):
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# Ensure src directory is accessible
sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.data_loader import (
    load_raw_data,
    load_cleaned_data,
    RAW_DATA_PATH,
    CLEANED_DATA_PATH,
    MODEL_METRICS_PATH,
    ANALYSIS_REPORT_PATH,
    FEATURE_IMPORTANCE_PATH,
    CHARTS_DIR,
    OUTPUTS_DIR,
)
from src.data_cleaning import clean_dataset
from src.exploratory_analysis import run_exploratory_analysis
from src.statistical_analysis import run_statistical_analysis
from src.regression_model import train_and_evaluate_regression
from src.satisfaction_model import train_and_evaluate_satisfaction_classifier
from src.recommendations import (
    generate_empirical_recommendations,
    generate_comprehensive_analysis_report,
)
from src.model_comparison import run_comprehensive_benchmarking


def print_header() -> None:
    """Print the application banner."""
    print("\n" + "=" * 60)
    print(" FOOD DELIVERY TIME & CUSTOMER SATISFACTION ANALYTICS")
    print("   Proactive Risk Intelligence & Conformal Prediction")
    print("=" * 60)


def print_menu() -> None:
    """Display the interactive terminal menu."""
    print_header()
    print("1. Run Complete Analysis (End-to-End)")
    print("2. View Dataset Summary")
    print("3. Run Data Cleaning")
    print("4. Run Exploratory Data Analysis")
    print("5. Run Statistical Analysis")
    print("6. Train and Evaluate Regression Model (Baseline)")
    print("7. Train and Evaluate Satisfaction Classifier (Baseline)")
    print("8. View Recommendations")
    print("9. Run Advanced Multi-Model & Risk Intelligence Benchmark")
    print("10. Exit")
    print("=" * 60)


def run_complete_analysis() -> None:
    """Execute the full end-to-end data science pipeline."""
    print("\n" + "#" * 68)
    print("       STARTING COMPLETE END-TO-END DATA SCIENCE PIPELINE")
    print("#" * 68)

    # 1. Load Raw Data
    print("\n[PHASE 1/7] Loading Raw Dataset...")
    df_raw = load_raw_data()
    print(f"[OK] Loaded {len(df_raw):,} records from {RAW_DATA_PATH.name}")

    # 2. Clean Data
    print("\n[PHASE 2/7] Executing Data Cleaning Pipeline...")
    df_cleaned, _ = clean_dataset(df_raw, save_path=CLEANED_DATA_PATH, verbose=True)

    # 3. Exploratory Data Analysis
    print("\n[PHASE 3/7] Running Exploratory Data Analysis & Generating Charts...")
    eda_results = run_exploratory_analysis(df_cleaned, verbose=True)

    # 4. Statistical Analysis
    print("\n[PHASE 4/7] Conducting Statistical Analysis & Correlation Tests...")
    stat_results = run_statistical_analysis(df_cleaned, verbose=True)

    # 5. Regression Modeling (Delivery Time Baseline)
    print("\n[PHASE 5/7] Training & Evaluating Multiple Linear Regression Baseline...")
    reg_results = train_and_evaluate_regression(df_cleaned, verbose=True)

    # 6. Satisfaction Classification (Random Forest Baseline)
    print("\n[PHASE 6/7] Training & Evaluating Random Forest Baseline Classifier...")
    clf_results = train_and_evaluate_satisfaction_classifier(df_cleaned, verbose=True)

    # 7. Advanced Multi-Model Benchmarking, Conformal Prediction & Risk Intelligence
    print("\n[PHASE 7/7] Running Advanced Multi-Model Benchmarking & Conformal Prediction...")
    benchmark_results = run_comprehensive_benchmarking(df_cleaned, verbose=True)

    # 8. Recommendations & Consolidated Report
    print("\n[FINALIZING] Generating Evidence-Based Recommendations & Comprehensive Report...")
    generate_empirical_recommendations(df_cleaned, verbose=True)
    report_file = generate_comprehensive_analysis_report(df_cleaned, reg_results, clf_results)

    # Final Summary of Deliverables
    print("\n" + "=" * 68)
    print("               PIPELINE EXECUTION COMPLETE")
    print("=" * 68)
    print("[+] All deliverables successfully generated:")
    print(f"  • Cleaned Dataset:         {CLEANED_DATA_PATH.resolve()}")
    print(f"  • Model Metrics Document:  {MODEL_METRICS_PATH.resolve()}")
    print(f"  • Comprehensive Report:    {report_file.resolve()}")
    print(f"  • Feature Importances:     {FEATURE_IMPORTANCE_PATH.resolve()}")
    print(f"  • Dynamic Dashboard JSON:  {(OUTPUTS_DIR / 'model_outputs.json').resolve()}")
    print(f"  • Visual Analytics Charts: {CHARTS_DIR.resolve()}")
    charts = list(CHARTS_DIR.glob("*.png"))
    for c in sorted(charts):
        print(f"      - {c.name}")
    print("=" * 68 + "\n")


def view_dataset_summary() -> None:
    """Display raw dataset preview, dimensions, and column types."""
    print("\n--- DATASET SUMMARY (RAW PROTOTYPE) ---")
    df_raw = load_raw_data()
    print(f"Dimensions: {df_raw.shape[0]:,} rows × {df_raw.shape[1]} columns")
    print(f"Storage Path: {RAW_DATA_PATH.resolve()}\n")
    print("Column Overview:")
    summary_df = df_raw.dtypes.reset_index()
    summary_df.columns = ["Column", "Data Type"]
    summary_df["Null Count"] = df_raw.isnull().sum().values
    summary_df["Null (%)"] = (df_raw.isnull().mean() * 100).round(2).values
    print(summary_df.to_string(index=False))

    print("\nFirst 5 Records Preview:")
    print(df_raw.head().to_string())
    print("\n" + "-" * 56)


def run_cleaning_option() -> None:
    """Trigger the data cleaning step."""
    df_raw = load_raw_data()
    clean_dataset(df_raw, save_path=CLEANED_DATA_PATH, verbose=True)


def run_eda_option() -> None:
    """Trigger the EDA step."""
    df = load_cleaned_data()
    run_exploratory_analysis(df, verbose=True)


def run_stats_option() -> None:
    """Trigger the Statistical Analysis step."""
    df = load_cleaned_data()
    run_statistical_analysis(df, verbose=True)


def run_regression_option() -> None:
    """Trigger the Regression Model step."""
    df = load_cleaned_data()
    train_and_evaluate_regression(df, verbose=True)


def run_classification_option() -> None:
    """Trigger the Classification Model step."""
    df = load_cleaned_data()
    train_and_evaluate_satisfaction_classifier(df, verbose=True)


def run_recommendations_option() -> None:
    """Trigger the Recommendations step."""
    df = load_cleaned_data()
    generate_empirical_recommendations(df, verbose=True)


def run_benchmark_option() -> None:
    """Trigger the Advanced Multi-Model Benchmark and Conformal Prediction step."""
    df = load_cleaned_data()
    run_comprehensive_benchmarking(df, verbose=True)


def interactive_loop() -> None:
    """Run the interactive terminal menu loop."""
    actions = {
        "1": run_complete_analysis,
        "2": view_dataset_summary,
        "3": run_cleaning_option,
        "4": run_eda_option,
        "5": run_stats_option,
        "6": run_regression_option,
        "7": run_classification_option,
        "8": run_recommendations_option,
        "9": run_benchmark_option,
    }

    while True:
        print_menu()
        try:
            choice = input("Enter your choice (1-10): ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\n\nExiting application. Goodbye!")
            sys.exit(0)

        if not choice:
            continue
        elif choice == "10":
            print("\nThank you for using Food Delivery Analytics System. Goodbye!\n")
            sys.exit(0)
        elif choice in actions:
            try:
                actions[choice]()
            except Exception as e:
                print(f"\n[!] An error occurred during execution: {e}")
                import traceback
                traceback.print_exc()
        else:
            print("\n[!] Invalid selection. Please enter a valid number between 1 and 10.")

        try:
            input("\nPress Enter to return to the main menu...")
        except (KeyboardInterrupt, EOFError):
            print("\n\nExiting application. Goodbye!")
            sys.exit(0)


def main() -> None:
    """Main function supporting both interactive menu and automated flag execution."""
    parser = argparse.ArgumentParser(
        description="Food Delivery Time and Customer Satisfaction Analytics System"
    )
    parser.add_argument(
        "--auto",
        "--all",
        action="store_true",
        help="Run complete analysis non-interactively and exit (ideal for automated testing/grading).",
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Run only data cleaning pipeline and exit.",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="Run multi-model benchmarking, uncertainty quantification, and risk intelligence.",
    )
    args = parser.parse_args()

    if args.auto:
        print("[*] Running in automated full-analysis mode...")
        run_complete_analysis()
        sys.exit(0)
    elif args.clean:
        print("[*] Running in automated data-cleaning mode...")
        run_cleaning_option()
        sys.exit(0)
    elif args.benchmark:
        print("[*] Running in automated benchmark mode...")
        run_benchmark_option()
        sys.exit(0)
    else:
        interactive_loop()


if __name__ == "__main__":
    main()
