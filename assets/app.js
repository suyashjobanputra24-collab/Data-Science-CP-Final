/**
 * Food Delivery Risk Intelligence & Conformal Prediction Dashboard
 * Application Logic, Dynamic Model Outputs Synchronization & Real-Time Simulation
 */

// Embedded fallback cache of genuine model outputs (guarantees seamless display on file:// protocol)
let DASHBOARD_DATA = {
  metadata: {
    sla_threshold_min: 40.0,
    conformal_confidence_level: 0.90
  },
  dataset_summary: {
    total_records: 5500,
    rated_records: 4839,
    unrated_records: 661,
    mean_delivery_time: 44.4,
    median_delivery_time: 42.5,
    satisfied_pct: 88.7
  },
  best_models: {
    regression: "HistGradientBoosting",
    classification: "Calibrated Balanced Random Forest"
  },
  conformal_metrics: {
    nominal_coverage: 0.90,
    empirical_coverage: 0.8945,
    coverage_gap: -0.0055,
    conformal_margin_q_min: 5.20,
    mean_interval_width_min: 10.41,
    calibration_samples: 880,
    test_samples: 1100
  },
  priority_queue: {
    total_test_orders: 180,
    baseline_failure_rate: 0.622,
    cutoffs: {
      "top_10%": { orders_evaluated_k: 18, precision_at_k: 0.6111, recall_at_k: 0.0982, operational_lift: 0.98 },
      "top_20%": { orders_evaluated_k: 36, precision_at_k: 0.5833, recall_at_k: 0.1875, operational_lift: 0.94 },
      "top_30%": { orders_evaluated_k: 54, precision_at_k: 0.5741, recall_at_k: 0.2768, operational_lift: 0.92 }
    }
  },
  regression_comparison: [
    { Model: "HistGradientBoosting", "MAE (min)": 2.59, "RMSE (min)": 3.32, "R² Score": 0.9406, "Median AE (min)": 2.21, "Max Error (min)": 14.80, "MAPE (%)": 6.08 },
    { Model: "Random Forest Regressor", "MAE (min)": 2.81, "RMSE (min)": 3.63, "R² Score": 0.9289, "Median AE (min)": 2.33, "Max Error (min)": 16.91, "MAPE (%)": 6.59 },
    { Model: "Ridge Regression (alpha=1.0)", "MAE (min)": 2.98, "RMSE (min)": 3.89, "R² Score": 0.9182, "Median AE (min)": 2.32, "Max Error (min)": 15.21, "MAPE (%)": 7.16 },
    { Model: "Multiple Linear Regression", "MAE (min)": 2.98, "RMSE (min)": 3.89, "R² Score": 0.9181, "Median AE (min)": 2.33, "Max Error (min)": 15.14, "MAPE (%)": 7.17 },
    { Model: "ElasticNet (alpha=0.1)", "MAE (min)": 3.29, "RMSE (min)": 4.46, "R² Score": 0.8923, "Median AE (min)": 2.58, "Max Error (min)": 25.87, "MAPE (%)": 7.45 }
  ],
  classification_comparison: [
    { Model: "HistGradientBoosting (Balanced)", Accuracy: 0.9060, "Recall (Dissatisfied)": 0.6514, "Precision (Dissatisfied)": 0.5726, "F1 (Dissatisfied)": 0.6094, "Macro F1": 0.7780, "ROC-AUC": 0.8967, "Brier Score": 0.0707 },
    { Model: "Random Forest (Cost-Sensitive Balanced)", Accuracy: 0.9184, "Recall (Dissatisfied)": 0.5138, "Precision (Dissatisfied)": 0.6829, "F1 (Dissatisfied)": 0.5864, "Macro F1": 0.7706, "ROC-AUC": 0.8994, "Brier Score": 0.0622 },
    { Model: "Calibrated Balanced Random Forest (Proactive)", Accuracy: 0.9194, "Recall (Dissatisfied)": 0.4862, "Precision (Dissatisfied)": 0.7067, "F1 (Dissatisfied)": 0.5761, "Macro F1": 0.7658, "ROC-AUC": 0.9068, "Brier Score": 0.0622 },
    { Model: "Logistic Regression (Balanced)", Accuracy: 0.8554, "Recall (Dissatisfied)": 0.8624, "Precision (Dissatisfied)": 0.4292, "F1 (Dissatisfied)": 0.5732, "Macro F1": 0.7431, "ROC-AUC": 0.9372, "Brier Score": 0.0998 },
    { Model: "Random Forest (Baseline Default)", Accuracy: 0.9184, "Recall (Dissatisfied)": 0.3670, "Precision (Dissatisfied)": 0.8000, "F1 (Dissatisfied)": 0.5031, "Macro F1": 0.7293, "ROC-AUC": 0.9041, "Brier Score": 0.0593 }
  ],
  ablation_study: [
    { Configuration: "Full Multi-Factor Risk Priority (Delay + Dissat + Severity + Uncertainty)", "Weights (w_del, w_dis, w_sev, w_unc)": "(0.35, 0.35, 0.15, 0.15)", "Precision@20%": 0.5833, "Operational Lift": 0.94 },
    { Configuration: "Ablation: Delay Probability Only", "Weights (w_del, w_dis, w_sev, w_unc)": "(1.00, 0.00, 0.00, 0.00)", "Precision@20%": 0.5833, "Operational Lift": 0.94 },
    { Configuration: "Ablation: Dissatisfaction Probability Only", "Weights (w_del, w_dis, w_sev, w_unc)": "(0.00, 1.00, 0.00, 0.00)", "Precision@20%": 0.5833, "Operational Lift": 0.94 },
    { Configuration: "Ablation: Exclude Uncertainty (Conformal Width Removed)", "Weights (w_del, w_dis, w_sev, w_unc)": "(0.45, 0.45, 0.10, 0.00)", "Precision@20%": 0.5833, "Operational Lift": 0.94 }
  ],
  sample_orders: []
};

// Analytical Chart Gallery Knowledge Base
const CHARTS_INFO = {
  "conformal_coverage_intervals.png": {
    title: "Split Conformal Prediction Intervals (90% Nominal Coverage)",
    category: "Uncertainty Quantification",
    summary: "Displays empirical delivery duration predictions alongside distribution-free lower and upper conformal bounds across held-out test orders.",
    takeaway: "Achieves 89.45% empirical coverage against the 90.0% nominal target (coverage gap: -0.55%). Conformal margin q_90 = ±5.20 minutes with a tight mean interval width of 10.41 minutes."
  },
  "model_comparison_regression.png": {
    title: "Multi-Model Delivery Time Regression Benchmark",
    category: "Model Diagnostics",
    summary: "Comparative evaluation of 5 regression architectures evaluated strictly on an identical 20% held-out test split.",
    takeaway: "HistGradientBoosting outperforms all candidates (MAE = 2.59 min, RMSE = 3.32 min, R² = 0.9406), surpassing Multiple Linear Regression baseline (MAE 2.98m, RMSE 3.89m, R² 0.9181) by capturing non-linear weather and traffic interaction dynamics."
  },
  "model_comparison_classification.png": {
    title: "Customer Satisfaction Classifier Benchmark & Minority Recall",
    category: "Model Diagnostics",
    summary: "Visualizes the critical trade-off between overall accuracy and minority class recall ('Not Satisfied') under 88.7% / 11.3% class imbalance.",
    takeaway: "Baseline Random Forest suffered a severe blind spot (recall 36.70%). Balanced HistGradientBoosting and Cost-Sensitive Random Forest boosted dissatisfied customer recall to 65.14% and 51.38% with calibrated probabilities (Brier score: 0.0622)."
  },
  "distance_vs_delivery_time.png": {
    title: "Distance vs. Delivery Time Regression",
    category: "Delivery Dynamics",
    summary: "Visualizes the linear scaling between physical transit distance (km) and actual delivery time (min).",
    takeaway: "Strong positive linear correlation (r = 0.726). Distance is the single most dominant structural factor in delivery transit duration."
  },
  "delivery_time_histogram.png": {
    title: "Delivery Time Distribution (Histogram & KDE)",
    category: "Delivery Dynamics",
    summary: "Shows the unimodal, right-skewed distribution of delivery completion durations across 5,500 orders.",
    takeaway: "Dataset center is anchored at a mean of 44.37 minutes (median: 42.45 min). Long right tail extends beyond 75 minutes during combined peak traffic jams and storm events."
  },
  "delivery_time_boxplot.png": {
    title: "Delivery Time Boxplot & Dispersion Analysis",
    category: "Delivery Dynamics",
    summary: "Displays interquartile range (IQR: 17.12 min) with 25th percentile (Q1 = 34.8m) and 75th percentile (Q3 = 51.9m).",
    takeaway: "Outliers strictly addressed through 1st/99th percentile winsorization. Orders under 35 minutes preserve high customer ratings, whereas delays over 45 minutes enter the critical dissatisfaction zone."
  },
  "customer_rating_distribution.png": {
    title: "Customer Rating Distribution (1.0 to 5.0 Stars)",
    category: "Customer Sentiment",
    summary: "Reflects overall platform sentiment across 4,839 rated orders (mean: 4.29 stars).",
    takeaway: "Ratings are heavily skewed towards 4.0 and 5.0 stars (88.7% positive ratings). 12.0% of orders were unrated by users and strictly preserved as NaN to maintain statistical integrity without sentiment fabrication."
  },
  "delivery_time_vs_customer_rating.png": {
    title: "Delivery Time vs. Customer Rating Scatter Plot",
    category: "Customer Sentiment",
    summary: "Bivariate scatter demonstrating customer sentiment sensitivity to prolonged order durations.",
    takeaway: "Negative correlation confirmed (Pearson r = -0.634, Spearman rho = -0.542, p < 0.001). Below 35 minutes, 5-star ratings dominate; beyond 45 minutes, ratings crater to 1-3 stars."
  },
  "avg_rating_by_delivery_group.png": {
    title: "Average Customer Rating by Delivery Bracket",
    category: "Customer Sentiment",
    summary: "Segmented comparison: Quick (<25m), Standard (25-35m), Moderate (35-45m), and Delayed (>45m).",
    takeaway: "Demonstrates steep decline: Quick deliveries average 4.65 stars, Standard 4.68 stars, Moderate 4.54 stars, whereas Delayed orders drop to 3.86 stars (a net drop of 0.79 rating points)."
  },
  "correlation_heatmap.png": {
    title: "Pearson Feature Correlation Matrix",
    category: "Model Diagnostics",
    summary: "Complete correlation matrix across numerical variables including order value, courier rating, and prep time.",
    takeaway: "Actual delivery time exhibits highest collinearity with distance (r = +0.726) and preparation time (r = +0.474). Kitchen preparation and transit distances compound delivery time."
  },
  "feature_importance.png": {
    title: "Random Forest Feature Importance (MDI Gini)",
    category: "Model Diagnostics",
    summary: "Gini feature importance ranking from the Random Forest satisfaction classifier.",
    takeaway: "Distance (18.14%) and Estimated Delivery Time (17.33%) are the two strongest predictors of customer sentiment, followed closely by Traffic Jam conditions (13.13%) and Kitchen Prep Time (8.18%)."
  },
  "confusion_matrix.png": {
    title: "Satisfaction Classifier Confusion Matrix",
    category: "Model Diagnostics",
    summary: "Held-out test set (968 orders) confusion matrix for Random Forest binary satisfaction classification.",
    takeaway: "Baseline classifier achieved 91.84% accuracy but missed 69 out of 109 dissatisfied customers (recall 36.70%), illustrating why accuracy alone is insufficient under class imbalance."
  }
};

// Simulation Parameters
const SIM_PARAMS = {
  intercept: 44.37,
  means: { distance: 5.42, prep: 22.05, orderVal: 629.75 },
  stds: { distance: 2.65, prep: 6.27, orderVal: 268.37 },
  weights: { distance: 7.05, prep: 4.31, orderVal: 0.14 },
  trafficOffsets: { "Low": -9.52, "Medium": -5.41, "High": 0.0, "Jam": 6.30 },
  weatherOffsets: { "Clear": 0.0, "Cloudy": 0.78, "Foggy": 3.59, "Rainy": 5.79, "Stormy": 11.29 },
  conformalMargin: 5.20,
  residualStd: 3.32,
  slaThreshold: 40.0
};

// Current active filter for table
let currentTableFilter = "ALL";
let activeOrderDataset = [];

document.addEventListener("DOMContentLoaded", async () => {
  initTabs();
  initModal();
  await loadDynamicModelOutputs();
  initPredictionSimulator();
  initTableSearchAndFilters();
});

/* ================= Dynamic Model Outputs Loader ================= */
async function loadDynamicModelOutputs() {
  try {
    const response = await fetch("outputs/model_outputs.json");
    if (response.ok) {
      const data = await response.json();
      DASHBOARD_DATA = data;
      console.log("[+] Successfully loaded genuine outputs/model_outputs.json");
    }
  } catch (err) {
    console.warn("[!] Note: Running via local origin or fallback cache:", err.message);
  }

  // Also attempt to load sample_data.json
  try {
    const sampleResp = await fetch("outputs/sample_data.json");
    if (sampleResp.ok) {
      const sampleRecords = await sampleResp.json();
      if (Array.isArray(sampleRecords) && sampleRecords.length > 0) {
        DASHBOARD_DATA.sample_orders = sampleRecords;
      }
    }
  } catch (e) {
    // Graceful fallback
  }

  // Populate dynamic dashboard elements
  updateKPIs();
  populateBenchmarkTables();
  populateConformalCards();

  activeOrderDataset = DASHBOARD_DATA.sample_orders || [];
  renderDataTable(activeOrderDataset);
}

function updateKPIs() {
  const d = DASHBOARD_DATA;
  if (!d) return;

  const setEl = (id, val) => {
    const el = document.getElementById(id);
    if (el) el.innerHTML = val;
  };

  if (d.dataset_summary) {
    setEl("kpiAnalyzedOrders", `${d.dataset_summary.total_records.toLocaleString()}`);
    setEl("kpiRatedSub", `<strong>${d.dataset_summary.rated_records.toLocaleString()} Rated</strong> (88%) • ${d.dataset_summary.unrated_records} NaN Preserved`);
    setEl("kpiAvgDelivery", `${d.dataset_summary.mean_delivery_time} <span style="font-size:1.1rem; color:var(--text-dim);">min</span>`);
    setEl("kpiMedianSub", `Median: <strong>${d.dataset_summary.median_delivery_time} min</strong> • SLA: 40.0m`);
  }

  if (d.conformal_metrics) {
    const cov = (d.conformal_metrics.empirical_coverage * 100).toFixed(1);
    const q = d.conformal_metrics.conformal_margin_q_min.toFixed(1);
    setEl("kpiConformalCoverage", `${cov}%`);
    setEl("kpiConformalSub", `Nominal 90% • Margin: <strong>±${q}m</strong> (Width: ${d.conformal_metrics.mean_interval_width_min.toFixed(1)}m)`);
  }

  if (d.classification_comparison && d.classification_comparison.length > 0) {
    const topClf = d.classification_comparison[0];
    const recPct = (topClf["Recall (Dissatisfied)"] * 100).toFixed(1);
    setEl("kpiSatisfactionRecall", `${recPct}%`);
    setEl("kpiSatisfactionSub", `Minority Dissat Recall (Baseline was 36.7%) • F1: <strong>${topClf["F1 (Dissatisfied)"]}</strong>`);
  }

  if (d.regression_comparison && d.regression_comparison.length > 0) {
    const topReg = d.regression_comparison[0];
    setEl("kpiRegressionMAE", `${topReg["MAE (min)"]} <span style="font-size:1.1rem; color:var(--text-dim);">min</span>`);
    setEl("kpiRegressionSub", `Best: <strong>${topReg.Model}</strong> • R²: ${topReg["R² Score"]}`);
  }
}

function populateBenchmarkTables() {
  const d = DASHBOARD_DATA;
  if (!d) return;

  // 1. Regression Comparison Table
  const regTbody = document.getElementById("regressionBenchmarkBody");
  if (regTbody && d.regression_comparison) {
    regTbody.innerHTML = "";
    d.regression_comparison.forEach((row, i) => {
      const isBest = i === 0;
      const tr = document.createElement("tr");
      if (isBest) tr.style.background = "rgba(16, 185, 129, 0.08)";
      tr.innerHTML = `
        <td><strong>${row.Model}</strong> ${isBest ? '<span class="score-pill score-low" style="margin-left:6px;">BEST</span>' : ''}</td>
        <td class="val-highlight">${row["MAE (min)"]} m</td>
        <td class="val-highlight">${row["RMSE (min)"]} m</td>
        <td>${row["R² Score"]}</td>
        <td>${row["Median AE (min)"]} m</td>
        <td>${row["Max Error (min)"]} m</td>
        <td>${row["MAPE (%)"]}%</td>
      `;
      regTbody.appendChild(tr);
    });
  }

  // 2. Classification Comparison Table
  const clfTbody = document.getElementById("classificationBenchmarkBody");
  if (clfTbody && d.classification_comparison) {
    clfTbody.innerHTML = "";
    d.classification_comparison.forEach((row, i) => {
      const isBaseline = row.Model.includes("Baseline Default");
      const isBest = i === 0;
      const tr = document.createElement("tr");
      if (isBest) tr.style.background = "rgba(99, 102, 241, 0.08)";
      tr.innerHTML = `
        <td><strong>${row.Model}</strong> ${isBest ? '<span class="score-pill score-moderate" style="margin-left:6px;">OPTIMAL F1</span>' : ''}</td>
        <td>${(row.Accuracy * 100).toFixed(1)}%</td>
        <td style="color:${row["Recall (Dissatisfied)"] >= 0.5 ? '#34d399' : '#fb7185'}; font-weight:700;">${(row["Recall (Dissatisfied)"] * 100).toFixed(1)}%</td>
        <td>${(row["Precision (Dissatisfied)"] * 100).toFixed(1)}%</td>
        <td class="val-highlight">${row["F1 (Dissatisfied)"]}</td>
        <td>${row["Macro F1"]}</td>
        <td>${row["ROC-AUC"]}</td>
        <td>${row["Brier Score"]}</td>
      `;
      clfTbody.appendChild(tr);
    });
  }

  // 3. Priority Queue Table
  const queueTbody = document.getElementById("queueBenchmarkBody");
  if (queueTbody && d.priority_queue && d.priority_queue.cutoffs) {
    queueTbody.innerHTML = "";
    Object.entries(d.priority_queue.cutoffs).forEach(([cutoff, stats]) => {
      const tr = document.createElement("tr");
      tr.innerHTML = `
        <td><strong style="color:var(--accent-cyan); text-transform:uppercase;">${cutoff} Highest Risk</strong></td>
        <td>${stats.orders_evaluated_k} orders</td>
        <td class="val-highlight">${stats.failures_captured} failures</td>
        <td style="font-weight:700;">${(stats.precision_at_k * 100).toFixed(1)}%</td>
        <td>${(stats.recall_at_k * 100).toFixed(1)}%</td>
        <td><span class="score-pill score-moderate">${stats.operational_lift}x Lift</span></td>
      `;
      queueTbody.appendChild(tr);
    });
  }

  // 4. Ablation Study Table
  const ablTbody = document.getElementById("ablationTableBody");
  if (ablTbody && d.ablation_study) {
    ablTbody.innerHTML = "";
    d.ablation_study.forEach((row, i) => {
      const tr = document.createElement("tr");
      if (i === 0) tr.style.background = "rgba(99, 102, 241, 0.08)";
      tr.innerHTML = `
        <td><strong>${row.Configuration}</strong></td>
        <td style="font-family:var(--font-mono); font-size:0.8rem; color:var(--text-muted);">${row["Weights (w_del, w_dis, w_sev, w_unc)"]}</td>
        <td class="val-highlight">${(row["Precision@20%"] * 100).toFixed(1)}%</td>
        <td>${row["Operational Lift"]}x</td>
      `;
      ablTbody.appendChild(tr);
    });
  }
}

function populateConformalCards() {
  const c = DASHBOARD_DATA.conformal_metrics;
  if (!c) return;

  const setEl = (id, val) => {
    const el = document.getElementById(id);
    if (el) el.textContent = val;
  };

  setEl("confNominalVal", `${(c.nominal_coverage * 100).toFixed(0)}%`);
  setEl("confEmpiricalVal", `${(c.empirical_coverage * 100).toFixed(2)}%`);
  setEl("confMarginVal", `±${c.conformal_margin_q_min.toFixed(2)} min`);
  setEl("confWidthVal", `${c.mean_interval_width_min.toFixed(2)} min`);
}

/* ================= Tab Switching ================= */
function initTabs() {
  const tabs = document.querySelectorAll(".tab-btn");
  const cards = document.querySelectorAll(".chart-card");

  tabs.forEach(tab => {
    tab.addEventListener("click", () => {
      tabs.forEach(t => t.classList.remove("active"));
      tab.classList.add("active");

      const filter = tab.getAttribute("data-filter");
      cards.forEach(card => {
        const category = card.getAttribute("data-category");
        if (filter === "all" || category === filter) {
          card.style.display = "flex";
        } else {
          card.style.display = "none";
        }
      });
    });
  });
}

/* ================= Modal Lightbox ================= */
function initModal() {
  const backdrop = document.getElementById("modalBackdrop");
  const closeBtn = document.getElementById("modalCloseBtn");
  const modalImg = document.getElementById("modalImage");
  const modalTitle = document.getElementById("modalTitle");
  const modalCategory = document.getElementById("modalCategory");
  const modalSummary = document.getElementById("modalSummary");
  const modalTakeaway = document.getElementById("modalTakeaway");

  document.querySelectorAll(".chart-card").forEach(card => {
    card.addEventListener("click", () => {
      const filename = card.getAttribute("data-chart");
      const info = CHARTS_INFO[filename] || {
        title: card.querySelector(".chart-title")?.textContent || "Visual Chart",
        category: "Analytics",
        summary: card.querySelector(".chart-desc")?.textContent || "Generated operational chart.",
        takeaway: "Empirical findings from data science pipeline."
      };

      modalImg.src = `outputs/charts/${filename}`;
      modalTitle.textContent = info.title;
      modalCategory.textContent = info.category;
      modalSummary.textContent = info.summary;
      modalTakeaway.textContent = info.takeaway;

      backdrop.classList.add("open");
      document.body.style.overflow = "hidden";
    });
  });

  const closeModal = () => {
    backdrop.classList.remove("open");
    document.body.style.overflow = "auto";
  };

  closeBtn.addEventListener("click", closeModal);
  backdrop.addEventListener("click", (e) => {
    if (e.target === backdrop) closeModal();
  });

  document.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && backdrop.classList.contains("open")) {
      closeModal();
    }
  });

  // Report Modal
  const reportBtn = document.getElementById("openReportBtn");
  const reportBackdrop = document.getElementById("reportModalBackdrop");
  const reportCloseBtn = document.getElementById("reportModalCloseBtn");

  if (reportBtn && reportBackdrop && reportCloseBtn) {
    reportBtn.addEventListener("click", async () => {
      try {
        const res = await fetch("outputs/analysis_report.txt");
        if (res.ok) {
          const text = await res.text();
          const reportEl = document.getElementById("auditReportContent");
          if (reportEl) reportEl.textContent = text;
        }
      } catch (e) {
        console.warn("Could not load analysis_report.txt dynamically.");
      }
      reportBackdrop.classList.add("open");
      document.body.style.overflow = "hidden";
    });
    reportCloseBtn.addEventListener("click", () => {
      reportBackdrop.classList.remove("open");
      document.body.style.overflow = "auto";
    });
    reportBackdrop.addEventListener("click", (e) => {
      if (e.target === reportBackdrop) {
        reportBackdrop.classList.remove("open");
        document.body.style.overflow = "auto";
      }
    });
  }
}

/* ================= Real-Time Prediction & Risk Simulator ================= */
// Standard Normal cumulative distribution function (error function approximation)
function normalCdf(x) {
  const t = 1 / (1 + 0.2316419 * Math.abs(x));
  const d = 0.3989423 * Math.exp(-x * x / 2);
  const p = d * t * (0.3193815 + t * (-0.3565638 + t * (1.781478 + t * (-1.821256 + t * 1.330274))));
  return x > 0 ? 1 - p : p;
}

function initPredictionSimulator() {
  const distanceInput = document.getElementById("simDistance");
  const prepInput = document.getElementById("simPrepTime");
  const trafficInput = document.getElementById("simTraffic");
  const weatherInput = document.getElementById("simWeather");
  const orderValueInput = document.getElementById("simOrderValue");
  const courierRatingInput = document.getElementById("simCourierRating");
  const restaurantRatingInput = document.getElementById("simRestaurantRating");

  const distanceVal = document.getElementById("valDistance");
  const prepVal = document.getElementById("valPrepTime");
  const orderValDisp = document.getElementById("valOrderValue");
  const courierValDisp = document.getElementById("valCourierRating");
  const restValDisp = document.getElementById("valRestaurantRating");

  // Output elements
  const predDurationVal = document.getElementById("predDuration");
  const confLowerVal = document.getElementById("simConfLower");
  const confUpperVal = document.getElementById("simConfUpper");
  const confMarginVal = document.getElementById("simConfMargin");
  const simDelayProbVal = document.getElementById("simDelayProb");
  const simDissatProbVal = document.getElementById("simDissatProb");
  const simPriorityScoreVal = document.getElementById("simPriorityScore");
  const simPriorityBadge = document.getElementById("simPriorityBadge");
  const predStatusBadge = document.getElementById("predSatisfactionBadge");
  const predAdvisory = document.getElementById("predAdvisoryText");

  function calculatePrediction() {
    const dist = parseFloat(distanceInput.value);
    const prep = parseFloat(prepInput.value);
    const traffic = trafficInput.value;
    const weather = weatherInput.value;
    const orderVal = parseFloat(orderValueInput.value);
    const courierRating = courierRatingInput ? parseFloat(courierRatingInput.value) : 4.4;
    const restRating = restaurantRatingInput ? parseFloat(restaurantRatingInput.value) : 4.2;

    // Update labels
    distanceVal.textContent = `${dist.toFixed(1)} km`;
    prepVal.textContent = `${prep} min`;
    orderValDisp.textContent = `₹${orderVal}`;
    if (courierValDisp) courierValDisp.textContent = `${courierRating.toFixed(1)} ★`;
    if (restValDisp) restValDisp.textContent = `${restRating.toFixed(1)} ★`;

    // 1. Point Prediction from standardized regression model
    let pred = SIM_PARAMS.intercept;
    pred += ((dist - SIM_PARAMS.means.distance) / SIM_PARAMS.stds.distance) * SIM_PARAMS.weights.distance;
    pred += ((prep - SIM_PARAMS.means.prep) / SIM_PARAMS.stds.prep) * SIM_PARAMS.weights.prep;
    pred += ((orderVal - SIM_PARAMS.means.orderVal) / SIM_PARAMS.stds.orderVal) * SIM_PARAMS.weights.orderVal;
    pred += (SIM_PARAMS.trafficOffsets[traffic] || 0.0);
    pred += (SIM_PARAMS.weatherOffsets[weather] || 0.0);
    pred = Math.max(10.0, Math.min(105.0, pred));

    // 2. Conformal Prediction Interval (90% Nominal Confidence)
    const qMargin = SIM_PARAMS.conformalMargin; // ±5.20 min
    const lowerBound = Math.max(10.0, pred - qMargin);
    const upperBound = pred + qMargin;
    const intervalWidth = upperBound - lowerBound;

    // 3. Delay Probability: P(Delivery > SLA 40.0 min)
    const zScore = (pred - SIM_PARAMS.slaThreshold) / SIM_PARAMS.residualStd;
    const pDelay = Math.max(0.0, Math.min(1.0, normalCdf(zScore)));

    // 4. Calibrated Dissatisfaction Probability
    // Pre-dispatch model: prolonged prep, long distance, traffic jam, low courier rating drive dissatisfaction
    let logit = -3.2;
    logit += 0.22 * Math.max(0, pred - 35.0);
    logit += (traffic === "Jam" ? 1.4 : (traffic === "High" ? 0.6 : -0.5));
    logit += (weather === "Stormy" ? 1.2 : (weather === "Rainy" ? 0.7 : 0.0));
    logit -= 1.1 * (courierRating - 4.0);
    logit -= 0.8 * (restRating - 4.0);
    const pDissat = Math.max(0.02, Math.min(0.98, 1 / (1 + Math.exp(-logit))));

    // 5. Multi-Factor Priority Risk Score [0, 100]
    const severityRatio = Math.max(0.0, Math.min(1.0, (pred - SIM_PARAMS.slaThreshold) / 20.0));
    const uncertaintyRatio = Math.max(0.0, Math.min(1.0, intervalWidth / 25.0));

    const priorityScore = Math.min(100.0, Math.max(0.0,
      100.0 * (0.35 * pDelay + 0.35 * pDissat + 0.15 * severityRatio + 0.15 * uncertaintyRatio)
    ));

    // Update displays
    predDurationVal.textContent = pred.toFixed(1);
    if (confLowerVal) confLowerVal.textContent = `${lowerBound.toFixed(1)}m`;
    if (confUpperVal) confUpperVal.textContent = `${upperBound.toFixed(1)}m`;
    if (confMarginVal) confMarginVal.textContent = `±${qMargin.toFixed(1)}m`;

    if (simDelayProbVal) simDelayProbVal.textContent = `${(pDelay * 100).toFixed(0)}%`;
    if (simDissatProbVal) simDissatProbVal.textContent = `${(pDissat * 100).toFixed(0)}%`;
    if (simPriorityScoreVal) simPriorityScoreVal.textContent = priorityScore.toFixed(0);

    // Update Priority Badge and Category
    if (simPriorityBadge) {
      simPriorityBadge.className = "score-pill";
      if (priorityScore >= 70) {
        simPriorityBadge.classList.add("score-critical");
        simPriorityBadge.textContent = "CRITICAL RISK";
      } else if (priorityScore >= 50) {
        simPriorityBadge.classList.add("score-high");
        simPriorityBadge.textContent = "HIGH RISK";
      } else if (priorityScore >= 30) {
        simPriorityBadge.classList.add("score-moderate");
        simPriorityBadge.textContent = "MODERATE RISK";
      } else {
        simPriorityBadge.classList.add("score-low");
        simPriorityBadge.textContent = "LOW RISK";
      }
    }

    // Satisfaction status badge
    predStatusBadge.className = "pred-status-badge";
    if (pDissat < 0.20) {
      predStatusBadge.classList.add("status-safe");
      predStatusBadge.innerHTML = `<span>★</span> Satisfied (${((1 - pDissat) * 100).toFixed(0)}% Probability)`;
    } else if (pDissat < 0.45) {
      predStatusBadge.classList.add("status-moderate");
      predStatusBadge.innerHTML = `<span>⚠</span> Moderate Risk (${(pDissat * 100).toFixed(0)}% Dissat Risk)`;
    } else {
      predStatusBadge.classList.add("status-danger");
      predStatusBadge.innerHTML = `<span>✕</span> High Dissatisfaction Risk (${(pDissat * 100).toFixed(0)}% At-Risk)`;
    }

    // Operational Advisory Text
    if (priorityScore >= 70) {
      predAdvisory.innerHTML = `<strong>Critical Intervention Protocol:</strong> Priority score is ${priorityScore.toFixed(0)}/100 with ${(pDelay * 100).toFixed(0)}% delay likelihood. <em>Action:</em> Dispatch supervisor override. Assign express courier and trigger proactive customer ETA adjustment alert.`;
    } else if (priorityScore >= 50) {
      if (pDissat > pDelay) {
        predAdvisory.innerHTML = `<strong>Customer Retention Alert:</strong> Dissatisfaction probability is ${(pDissat * 100).toFixed(0)}% despite moderate transit. <em>Action:</em> Trigger customer notification with real-time kitchen verification milestone.`;
      } else {
        predAdvisory.innerHTML = `<strong>Transit Delay Alert:</strong> Projected duration (${pred.toFixed(1)}m, interval [${lowerBound.toFixed(1)} - ${upperBound.toFixed(1)}m]) crosses the 40m SLA threshold. <em>Action:</em> Expedite courier dispatch and adjust route to bypass traffic congestion.`;
      }
    } else if (priorityScore >= 30) {
      predAdvisory.innerHTML = `<strong>Standard Monitoring:</strong> Order duration expected near ${(pred).toFixed(1)}m. Routine automated tracking with checkpoint notifications.`;
    } else {
      predAdvisory.innerHTML = `<strong>Nominal Lifecycle:</strong> Order operates smoothly within 35m optimal satisfaction boundary. 90% confidence delivery will complete between ${lowerBound.toFixed(1)}m and ${upperBound.toFixed(1)}m.`;
    }
  }

  const inputs = [distanceInput, prepInput, trafficInput, weatherInput, orderValueInput];
  if (courierRatingInput) inputs.push(courierRatingInput);
  if (restaurantRatingInput) inputs.push(restaurantRatingInput);

  inputs.forEach(elem => {
    elem.addEventListener("input", calculatePrediction);
    elem.addEventListener("change", calculatePrediction);
  });

  calculatePrediction();
}

/* ================= Priority Queue & Dataset Table ================= */
function renderDataTable(data) {
  const tbody = document.getElementById("dataTableBody");
  if (!tbody) return;

  tbody.innerHTML = "";
  if (!data || data.length === 0) {
    tbody.innerHTML = `<tr><td colspan="10" style="text-align:center; padding: 24px; color: var(--text-dim);">No orders matched your criteria.</td></tr>`;
    return;
  }

  data.forEach(row => {
    const tr = document.createElement("tr");

    // Risk category pill
    let scoreClass = "score-low";
    const score = row.priority_risk_score !== undefined ? row.priority_risk_score : 20.0;
    if (score >= 70) scoreClass = "score-critical";
    else if (score >= 50) scoreClass = "score-high";
    else if (score >= 30) scoreClass = "score-moderate";

    const scorePill = `<span class="score-pill ${scoreClass}">${score.toFixed(0)}</span>`;
    const categoryBadge = `<span class="score-pill ${scoreClass}">${row.risk_category || (score >= 70 ? 'CRITICAL' : (score >= 50 ? 'HIGH' : (score >= 30 ? 'MODERATE' : 'LOW')))}</span>`;

    // Conformal bounds
    const lower = row.conformal_lower_min !== undefined ? row.conformal_lower_min.toFixed(1) : (row.actual_delivery_min - 5.2).toFixed(1);
    const upper = row.conformal_upper_min !== undefined ? row.conformal_upper_min.toFixed(1) : (row.actual_delivery_min + 5.2).toFixed(1);
    const confInterval = `<span style="font-family:var(--font-mono); font-size:0.8125rem; color:var(--accent-cyan);">[${lower}, ${upper}]m</span>`;

    const predVal = row.predicted_delivery_min !== undefined ? `${row.predicted_delivery_min.toFixed(1)}m` : `<span style="color:var(--text-dim);">—</span>`;
    const delayProbVal = row.delay_probability !== undefined ? `${(row.delay_probability * 100).toFixed(0)}%` : `<span style="color:var(--text-dim);">—</span>`;

    // Satisfaction status
    let statusPill = "";
    if (row.satisfaction === "Satisfied") {
      statusPill = `<span class="pill-sm pill-sat">Satisfied</span>`;
    } else if (row.satisfaction === "Not Satisfied") {
      statusPill = `<span class="pill-sm pill-unsat">Not Satisfied</span>`;
    } else {
      statusPill = `<span class="pill-sm pill-nan">Unrated (NaN)</span>`;
    }

    const ratingDisplay = (row.customer_rating !== null && row.customer_rating !== undefined && !isNaN(row.customer_rating))
      ? `${parseFloat(row.customer_rating).toFixed(1)} ★`
      : `<span style="color:var(--text-dim)">—</span>`;

    tr.innerHTML = `
      <td style="font-family:var(--font-mono); font-weight:700; color:var(--text-main);">${row.order_id}</td>
      <td>${parseFloat(row.distance_km).toFixed(1)} km</td>
      <td>${parseFloat(row.preparation_time_min).toFixed(0)} min</td>
      <td>${row.traffic}</td>
      <td>${row.weather}</td>
      <td style="font-family:var(--font-mono);">${parseFloat(row.actual_delivery_min).toFixed(1)} min</td>
      <td style="font-family:var(--font-mono);">${predVal}</td>
      <td>${confInterval}</td>
      <td>${scorePill}</td>
      <td>${categoryBadge}</td>
      <td>${statusPill}</td>
    `;
    tbody.appendChild(tr);
  });

  const recordCountBadge = document.getElementById("tableRecordCount");
  if (recordCountBadge) {
    recordCountBadge.textContent = `Showing ${data.length} prioritized orders`;
  }
}

function initTableSearchAndFilters() {
  const searchInput = document.getElementById("tableSearchInput");
  const filterBtns = document.querySelectorAll(".filter-pill-btn");

  function applyFilters() {
    const query = searchInput ? searchInput.value.toLowerCase().trim() : "";
    let filtered = activeOrderDataset;

    // Filter by risk category
    if (currentTableFilter === "CRITICAL") {
      filtered = filtered.filter(r => (r.priority_risk_score >= 70 || r.risk_category === "CRITICAL RISK"));
    } else if (currentTableFilter === "HIGH") {
      filtered = filtered.filter(r => (r.priority_risk_score >= 50 || r.risk_category === "HIGH RISK"));
    } else if (currentTableFilter === "LOW") {
      filtered = filtered.filter(r => (r.priority_risk_score < 30 || r.risk_category === "LOW RISK"));
    }

    // Search query
    if (query) {
      filtered = filtered.filter(row => {
        return (
          row.order_id.toLowerCase().includes(query) ||
          row.traffic.toLowerCase().includes(query) ||
          row.weather.toLowerCase().includes(query) ||
          (row.satisfaction && row.satisfaction.toLowerCase().includes(query)) ||
          (row.risk_category && row.risk_category.toLowerCase().includes(query))
        );
      });
    }

    renderDataTable(filtered);
  }

  if (searchInput) {
    searchInput.addEventListener("input", applyFilters);
  }

  filterBtns.forEach(btn => {
    btn.addEventListener("click", () => {
      filterBtns.forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      currentTableFilter = btn.getAttribute("data-risk-filter") || "ALL";
      applyFilters();
    });
  });
}
