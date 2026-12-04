# Comprehensive Viva Voce Preparation Guide & Examiner Q&A
## Food Delivery Time Prediction and Customer Satisfaction Risk Intelligence

**Target Audience:** TY Computer Engineering Student (Mid-Sem Review / Final Capstone Defense)  
**Tone:** Academically rigorous, beginner-to-intermediate accessible, mathematically precise, zero hand-waving  
**Project Workspace:** `c:/VIT/TY/DS/CP`  

---

### Quick Reference: Key Numbers to Memorize

| Metric / Parameter | Value | What It Represents |
| :--- | :---: | :--- |
| **Dataset Size** | 5,500 records | Total clean records (5,530 raw minus 30 duplicates) |
| **Unrated Orders** | 661 records (12.02%) | Legitimate customer non-responses kept as `NaN` (not fabricated) |
| **Best Regressor** | HistGradientBoosting | $\text{MAE} = 2.59\text{ min}$, $\text{RMSE} = 3.32\text{ min}$, $R^2 = 0.9406$ |
| **Baseline Regressor** | Multiple Linear Regression | $\text{MAE} = 2.98\text{ min}$, $\text{RMSE} = 3.89\text{ min}$, $R^2 = 0.9181$ |
| **Baseline Classifier Blind Spot** | Default Random Forest | Accuracy = 91.84%, but **Recall on Dissatisfied = only 36.70%** |
| **Upgraded Classifier** | HistGradientBoosting (Balanced) | Recall on Dissatisfied = **65.14%**, F1 = **0.6094** |
| **Calibrated Model** | Calibrated Balanced RF | Accuracy = 91.94%, Precision = 70.67%, **Brier Score = 0.0622** |
| **Nominal Conformal Target** | 90.0% | Chosen confidence level ($1 - \alpha = 0.90$) |
| **Empirical Conformal Coverage**| **89.45%** | Measured test coverage on 1,100 unseen orders (gap: -0.55%) |
| **Conformal Margin ($q_{0.90}$)** | $\pm 5.20\text{ minutes}$ | Finite-sample adjusted non-conformity quantile (Width: 10.41 min) |
| **SLA Threshold ($\tau_{\text{SLA}}$)** | 40.0 minutes | Configurable delivery time commitment |
| **Risk Priority Weights** | 0.35, 0.35, 0.15, 0.15 | Delay Prob (0.35), Dissat Prob (0.35), Severity (0.15), Uncertainty (0.15) |

---

### Core Conceptual Questions (Foundations)

#### Q1: "Why did you choose Python instead of R or another language?"
> **Answer:**  
> "We selected Python because it represents the production standard for end-to-end data science systems. While R is excellent for standalone statistical modeling, Python seamlessly bridges the entire lifecycle: high-performance data manipulation (`pandas`, `numpy`), rigorous machine learning and calibration pipelines (`scikit-learn`), uncertainty quantification (`scipy`), and interactive web dashboard integration (`http.server` with vanilla JavaScript). Furthermore, Python's unified object-oriented API ensures strict reproducibility and automated unit testing via standard library `unittest`."

#### Q2: "How does Regression fundamentally differ from Classification in your project?"
> **Answer:**  
> "In our project, we solve two complementary problems:
> 1. **Regression** predicts a *continuous numerical quantity*: the actual elapsed delivery duration in minutes (`actual_delivery_min`). The target space is $\mathbb{R}^+$, evaluated using distance-based metrics like MAE and RMSE.
> 2. **Classification** predicts a *discrete categorical outcome*: whether a customer will be `Satisfied` or `Not Satisfied` based on pre-dispatch indicators. The target space is $\{0, 1\}$, evaluated using threshold-based metrics like Precision, Recall, F1-score, and ROC-AUC."

#### Q3: "Explain MAE, RMSE, and R² in simple terms. Why is RMSE always higher than MAE?"
> **Answer:**  
> - **Mean Absolute Error (MAE):** The average absolute difference between predicted and actual delivery times. In our best model, $\text{MAE} = 2.59$ minutes, meaning our predictions are off by an average of about 2.6 minutes.
> - **Root Mean Squared Error (RMSE):** The square root of the mean squared differences. In our model, $\text{RMSE} = 3.32$ minutes.
> - **Why RMSE > MAE:** Because RMSE squares the residuals before averaging, it penalizes larger errors disproportionately. An error of 10 minutes contributes 100 to the sum of squares, whereas a 2-minute error contributes only 4. When RMSE is notably higher than MAE, it reveals that a small subset of orders experienced large prediction deviations (e.g., severe storm or gridlock outliers).
> - **R-squared ($R^2$):** The coefficient of determination, measuring the proportion of variance in delivery time explained by our model compared to a naive mean baseline. Our $R^2 = 0.9406$ indicates that 94.06% of delivery time variation is captured by our features."

---

### Classification & Class Imbalance Questions

#### Q4: "Your baseline Random Forest had 91.84% accuracy. Why wasn't that good enough?"
> **Answer:**  
> "This is a classic illustration of the **Accuracy Paradox** under severe class imbalance. In our dataset, satisfied orders represent 88.7% of all deliveries, while dissatisfied orders represent only 11.3%. A naive model that predicts 'Satisfied' for every order would achieve 88.7% accuracy while being completely useless for operational intervention.
> 
> When we inspected the baseline Random Forest, we discovered a dangerous blind spot: its **Recall on dissatisfied customers was only 36.70%**. It completely missed 69 out of 109 dissatisfied orders in our test set! By introducing cost-sensitive class balancing (`class_weight='balanced'`), our upgraded HistGradientBoosting increased recall on dissatisfied customers to **65.14%**, allowing dispatchers to detect nearly twice as many at-risk customers."

#### Q5: "Define Precision, Recall, and F1-score in the context of customer dissatisfaction."
> **Answer:**  
> - **Recall (Sensitivity):** Of all orders that *actually* resulted in customer dissatisfaction, what fraction did our model catch before delivery?  
>   $$\text{Recall} = \frac{\text{True Positives}}{\text{True Positives} + \text{False Negatives}}$$  
>   *Baseline = 36.70% $\rightarrow$ Upgraded = 65.14%.*
> - **Precision:** When our model flags an order as 'Not Satisfied', how often is it actually correct?  
>   $$\text{Precision} = \frac{\text{True Positives}}{\text{True Positives} + \text{False Positives}}$$  
>   *Our Calibrated Random Forest achieved 70.67% precision.*
> - **F1-Score:** The harmonic mean of precision and recall. It balances false alarms against missed detections:  
>   $$F_1 = 2 \cdot \frac{\text{Precision} \cdot \text{Recall}}{\text{Precision} + \text{Recall}}$$  
>   *Baseline F1 = 0.5031 $\rightarrow$ Upgraded F1 = 0.6094.*"

#### Q6: "What is Probability Calibration and why is the Brier Score important?"
> **Answer:**  
> "Standard tree ensembles like Random Forest output class probabilities based on the proportion of votes among individual trees. However, these raw fractions are often poorly calibrated—an output of 0.80 does not necessarily mean there is an 80% empirical probability of occurrence.
> 
> To use satisfaction predictions inside our risk scoring formula, we need true probabilities. We applied **Platt Scaling** (via `CalibratedClassifierCV`), which fits a logistic sigmoid mapping to the ensemble scores using cross-validation. We measured calibration quality using the **Brier Score**, which calculates the mean squared difference between predicted probabilities and actual binary outcomes (analogous to MSE for probabilities). Our calibrated model achieved a Brier score of **0.0622** (where 0.0 is perfect calibration), validating that our probabilities are trustworthy."

---

### Uncertainty & Conformal Prediction Questions

#### Q7: "What is Conformal Prediction, and why did you use it instead of standard confidence intervals?"
> **Answer:**  
> "Standard regression models produce a single point prediction (e.g., '35 minutes'). But in logistics, point predictions hide risk. Standard statistical confidence intervals (like in OLS) rely on rigid parametric assumptions—specifically that residuals are normally distributed with constant variance (homoscedasticity). In real food delivery, traffic jams and weather violate these assumptions.
> 
> **Conformal Prediction** is a modern, mathematically rigorous framework for **distribution-free uncertainty quantification**. It provides finite-sample coverage guarantees without making any distributional assumptions about the underlying data or the machine learning model. The only mathematical requirement is **exchangeability** of the data."

#### Q8: "Walk me through how your Conformal Prediction intervals were calculated."
> **Answer:**  
> "We implemented inductive **Split Conformal Prediction**:
> 1. We split our training data into a training set ($N=3,520$) and an independent calibration set ($N=880$).
> 2. We trained our gradient boosting regressor on the training set.
> 3. On the calibration set, we computed the absolute prediction residuals: $R_i = |y_i - \hat{y}_i|$.
> 4. For a 90% confidence level ($\alpha = 0.10$), we applied the finite-sample correction formula:  
>    $$p = \frac{\lceil (n_{\text{cal}} + 1)(1 - \alpha) \rceil}{n_{\text{cal}}} = \frac{\lceil 881 \times 0.90 \rceil}{880} = \frac{793}{880} \approx 0.90114$$
> 5. We took the 0.90114 quantile of the calibration residuals, which equaled **5.20 minutes**.
> 6. For any new order, the 90% prediction interval is $[\hat{y} - 5.20, \; \hat{y} + 5.20]$ minutes.
> 7. When tested on 1,100 unseen test orders, this produced an empirical coverage of **89.45%**, validating the theoretical guarantee."

---

### Custom Risk Intelligence Algorithm Questions

#### Q9: "Explain the Custom Risk Priority Score formula and why those weights were chosen."
> **Answer:**  
> "The Composite Risk Priority Score ($S \in [0, 100]$) translates disparate model predictions into a single operational triage metric for dispatchers:
> $$S = 100 \times [0.35 \cdot P(\text{Delay}) + 0.35 \cdot P(\text{Dissat}) + 0.15 \cdot \text{Severity} + 0.15 \cdot \text{Uncertainty}]$$
> 
> - **$P(\text{Delay})$ (Weight: 0.35):** The probability of exceeding the 40-minute SLA, calculated parametrically from the conformal interval width.
> - **$P(\text{Dissat})$ (Weight: 0.35):** The probability of customer dissatisfaction, predicted by our calibrated classifier using pre-dispatch features.
> - **Severity (Weight: 0.15):** How far beyond the SLA the delivery is projected to go ($\text{clip}((\hat{y} - 40)/20, 0, 1)$). A 50-minute delivery is much worse than a 41-minute delivery.
> - **Uncertainty (Weight: 0.15):** The normalized width of the conformal prediction interval ($\text{clip}(\text{width}/20, 0, 1)$). Higher volatility increases operational risk.
> 
> The weights sum to 1.00. We allocate 70% to direct risk probabilities and 30% to magnitude and uncertainty buffers, ensuring a balanced triage mechanism."

#### Q10: "How do operational action recommendations work?"
> **Answer:**  
> "The composite score maps into four rule-based operational tiers:
> - **$S < 30$ (Low Risk):** Normal automated monitoring; standard dispatch queue.
> - **$30 \le S < 55$ (Moderate Risk):** Automated courier push notification; monitor kitchen handoff.
> - **$55 \le S < 75$ (High Risk):** Proactive customer status update sent via app; kitchen escalation alert.
> - **$S \ge 75$ (Critical Risk):** Immediate supervisor review; assign priority express courier to prevent imminent customer churn."

---

### Data Leakage & Integrity Questions

#### Q11: "What is Data Leakage and how did you prevent it in this project?"
> **Answer:**  
> "Data leakage occurs when information from outside the training dataset or information unavailable at the time of prediction is inadvertently introduced into the model.
> 
> We enforced strict anti-leakage protocols:
> 1. **Temporal Pre-Dispatch Boundary:** To predict customer dissatisfaction *before* the order arrives, we strictly excluded post-delivery variables (`actual_delivery_min`, `customer_rating`, and final `satisfaction`) from our feature set. We only used variables known at kitchen dispatch: distance, preparation time, traffic, weather, order time, item count, and merchant ratings.
> 2. **Transformer Isolation:** All scalers and categorical encoders were fitted *only* on the training split, and then applied to transform the test split.
> 3. **Separate Test Split:** Final model evaluation was performed on an untouched 20% test partition."

#### Q12: "Why does Feature Importance not prove Causality?"
> **Answer:**  
> "Feature importance in Random Forest measures the reduction in Gini impurity achieved by splitting on a given feature across all decision trees. In our model, `preparation_time_min` and `distance_km` have high feature importance.
> 
> However, **correlation is not causation**. High feature importance merely proves that a feature is strongly predictive in the dataset; it does not prove that intervening on that feature will directly alter the outcome. For example, high order values might correlate with longer delivery times simply because larger orders take longer to cook. A business must conduct randomized controlled trials (A/B testing) to establish true causal relationships before enforcing operational mandates."

---

### Limitations & Critical Defense Questions

#### Q13: "What are the limitations of your project?"
> **Answer:**  
> "We explicitly document four key limitations:
> 1. **Synthetic Prototype Provenance:** The dataset is a mathematically modeled academic prototype. While realistic, real-world telematics will present additional human factors and GPS sensor drift.
> 2. **Static Traffic Labels:** Traffic is represented as discrete categories (`Low`, `Medium`, `High`, `Jam`) rather than dynamic live routing graphs.
> 3. **Unrated Order Self-Selection:** 12.02% of customers did not rate their delivery. We preserved these as missing values rather than imputing ratings, acknowledging that unrated orders may introduce response bias.
> 4. **Exchangeability Boundary:** Conformal prediction assumes data exchangeability; sudden macroeconomic shocks or severe unmodeled weather events will require real-time recalibration."

#### Q14: "What does your project prove, and what does it NOT prove?"
> **Answer:**  
> - **What it DOES prove:** It proves that modern gradient boosting and calibrated classification significantly outperform standard linear regression and unweighted models; that finite-sample conformal prediction provides valid 90% confidence bounds ($\pm 5.20$ min) on held-out test data; and that multi-factor risk scoring effectively prioritizes operational dispatches.
> - **What it does NOT prove:** It does not prove that dispatching couriers differently will automatically eliminate traffic delays or reduce operational costs. That requires live operational A/B testing in production."
