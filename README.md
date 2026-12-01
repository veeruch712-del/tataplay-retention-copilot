# Tata Play Subscriber Retention & Support Copilot

## Overview

The **Tata Play Subscriber Retention & Support Copilot** is an end-to-end data engineering, predictive machine learning, customer segmentation, and offline language-model decision support pipeline built on synthetic subscriber, recharge, plan, support ticket, and policy data (all monetary values in **INR**).

The system resolves three core operational challenges across four connected modules (`part_a.py` through `part_d.py`):
1. **Data Foundation (`part_a.py`):** Audits raw subscriber and recharge exports, applies deterministic cleaning rules without imputing missing values, and loads trusted tables into `data/tataplay.db` for SQL analytics.
2. **Churn Prediction (`part_b.py`):** Engineers leakage-free recharge behavior features as of `2026-03-31`, validates preprocessing and hyperparameter tuning strictly on training folds, selects a cost-optimal classification threshold on validation data, and scores the holdout test set once.
3. **Segmentation & Revenue at Risk (`part_c.py`):** Segments subscribers via K-means clustering, models next-cycle recharge spend under severe multicollinearity using regularized regression, and ranks test subscribers by expected revenue at risk (`churn_probability * predicted_next_recharge_inr`).
4. **Support & Retention Copilot (`part_d.py`):** Implements a resilient offline LLM client (`call_llm`), few-shot ticket classification, Pydantic-validated structured extraction with self-correction retries, ChromaDB policy retrieval with similarity-threshold fallback, and policy-grounded retention briefs for top-priority subscribers.

---

## Reproduce

Run the following commands in order from a clean clone of this repository using Python 3.11 or 3.12:

1. `python -m venv .venv`
2. `source .venv/bin/activate`
3. `pip install -r requirements.txt`
4. `python generate_data.py`
5. `python part_a.py`
6. `python part_b.py`
7. `python part_c.py`
8. `python part_d.py`

On Windows PowerShell, replace step 2 with `.venv\Scripts\Activate.ps1`. Running `python generate_data.py` prints the exact verification line:
`generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`

---

## Part A: Data Foundation

### Raw Table Audit

No missing values were imputed in Part A.

#### `data/raw/subscribers.csv` (2,415 rows, 13 columns)

| Column | Data Type | Missing Count | Missing % | Audit Finding |
| :--- | :--- | ---: | ---: | :--- |
| `subscriber_id` | object | 0 | 0.00% | 2,400 distinct IDs; 15 exact duplicate rows |
| `city` | object | 0 | 0.00% | 22 raw city spelling/case variants |
| `plan_id` | object | 0 | 0.00% | 6 valid plan codes (`PLN01`–`PLN06`) |
| `tenure_months` | int64 | 0 | 0.00% | Integer tenure in months |
| `age` | float64 | 99 | 4.10% | 99 blank ages + 6 out-of-range ages (`<10` or `>100`) |
| `payment_mode` | object | 116 | 4.80% | 116 blank payment modes retained as missing |
| `auto_renew` | object | 0 | 0.00% | 6 raw spelling/case variants (`Yes`, `yes`, `Y`, `No`, `no`, `N`) |
| `monthly_recharge_inr` | int64 | 0 | 0.00% | Base monthly recharge amount in INR |
| `hours_watched_per_week` | float64 | 0 | 0.00% | Weekly viewing hours |
| `support_tickets_6m` | int64 | 0 | 0.00% | 6-month support ticket count |
| `closure_request_logged` | int64 | 0 | 0.00% | Post-window leakage indicator |
| `next_cycle_recharge_inr` | float64 | 516 | 21.37% | 516 blank values (churned/unobserved next cycle) |
| `churned` | int64 | 0 | 0.00% | April 2026 churn target (`0` or `1`) |

#### `data/raw/recharges.csv` (13,055 rows, 6 columns)

| Column | Data Type | Missing Count | Missing % | Audit Finding |
| :--- | :--- | ---: | ---: | :--- |
| `recharge_id` | object | 0 | 0.00% | 12,995 distinct IDs; 60 exact duplicate rows |
| `subscriber_id` | object | 0 | 0.00% | 10 rows reference unknown subscriber IDs not in `subscribers.csv` |
| `recharge_date` | object | 0 | 0.00% | Mixed date strings parsed to `YYYY-MM-DD` |
| `amount_inr` | object | 0 | 0.00% | 366 non-numeric text/formatted amounts |
| `status` | object | 0 | 0.00% | 6 raw case/spelling variants |
| `payment_channel` | object | 0 | 0.00% | Payment channel string |

### Cleaning Rules & Verification Counts

1. **Deduplicate Subscribers:** Dropped 15 exact duplicate rows, leaving **2,400** unique subscribers.
2. **Standardize Cities:** Mapped 22 raw variants (`Bangalore` -> `Bengaluru`, `Bombay` -> `Mumbai`, `Madras` -> `Chennai`, `Calcutta` -> `Kolkata`, `New Delhi` -> `Delhi`, `Hyd` -> `Hyderabad`) into **7 canonical cities**: Mumbai (`524`), Delhi (`436`), Chennai (`391`), Bengaluru (`386`), Hyderabad (`262`), Pune (`245`), Kolkata (`156`).
3. **Standardize Auto-Renew:** Mapped 6 raw variants into `No` (**1,355**) and `Yes` (**1,045**).
4. **Validate Age Bounds:** Converted **6** ages outside `[10, 100]` to `NaN` (total `105` missing ages; no values imputed).
5. **Target Distribution:** **514** churned subscribers (**21.42%**) and 1,886 retained subscribers.
6. **Deduplicate & Filter Recharges:** Dropped 60 exact duplicate rows (`12,995` unique `recharge_id`s) and removed **10** orphan rows with unknown `subscriber_id`s, yielding **12,985** clean recharge rows.
7. **Normalize Status & Reconstruct Amounts:** Lower-cased `status` (`success`: **11,442**, `failed`: **1,422**, `pending`: **121**), parsed dates, and rebuilt **364** non-numeric text amounts from the subscriber's `monthly_recharge_inr`. Total successful recharge revenue is **INR 6,457,573**.

### SQLite Database & Query Results (`data/tataplay.db`, `sql/queries.sql`)

| Query | Description | Key Result & Verification |
| :--- | :--- | :--- |
| **Q1** | Revenue by plan (`success` only) | Top plan **Premium**: total revenue **INR 1,471,199**, average **INR 860.35**, **339** distinct subscribers (confirmed with pandas). |
| **Q2** | Subscribers with zero successful recharges (`LEFT JOIN`) | **76** subscribers never completed a successful recharge (**68** have `tenure_months = 0`). An `INNER JOIN` drops subscribers without matching rows in `recharges`, hiding all 76 zero-recharge accounts. |
| **Q3** | Within-city subscriber revenue rankings | `RANK()`, `DENSE_RANK()`, and `ROW_NUMBER()` (tie-broken by `subscriber_id`) yield rank-1 counts: Bengaluru `10`, Chennai `10`, Delhi `5`, Hyderabad `5`, Kolkata `2`, Mumbai `6`, Pune `4`. |
| **Q4** | Running recharge total for `IP00010` | **5** successful recharge rows ordered by date and ID, ending at cumulative total **INR 2,490**. |

---

## Part B: Churn Prediction

### Problem Framing

| Framing Dimension | Specification |
| :--- | :--- |
| **Decision Driven** | Which subscribers should receive proactive retention outreach before April 2026 billing renewal. |
| **Actor & Action** | Retention desk agents contact flagged subscribers with targeted retention offers or auto-renew assistance. |
| **Exact Target Column** | `churned` (`1` = cancelled in April 2026, `0` = retained). |
| **Target Type & Class Balance** | Binary category; **514 of 2,400 (21.42%)** positive churners. |
| **Asymmetric Error Costs** | False Negative (missed churner) = **INR 1,200**; False Positive (unnecessary offer) = **INR 300**. |

### Feature Engineering, Split & Leakage Audit

* **Engineered Recharge Features (as of `2026-03-31`):** `n_success_6m`, `n_failed_6m`, and `recency_days` (missing for **76** subscribers with no successful recharge).
* **Data Split Order & Leakage Prevention:** Stratified 20% holdout test split (`random_state=42`) first, followed by a 75/25 stratified split on the remaining 80%, producing **1,440 train / 480 validation / 480 test** rows (**308 / 103 / 103** churners). **No test row was ever used for imputing, scaling, one-hot encoding, hyperparameter selection, or threshold selection.**
* **Leakage Proof:** `closure_request_logged` and `next_cycle_recharge_inr` are post-cutoff outcomes unknown at prediction time. Including them inflates Random Forest accuracy to **0.983** (`F1 = 0.961`); removing them yields realistic generalization (**~0.82 accuracy**, **~0.51 F1**).
* **Preprocessing (`ColumnTransformer`):** Fitted strictly on the 1,440 training rows (`SimpleImputer(strategy="median")` + `StandardScaler` on numeric features, learned training `median age = 38.0`; `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder` on categoricals), outputting **31** encoded feature columns.

### Baselines, Depth Sweep & Cross-Validation Tuning

* **Baselines & Depth Sweep (1 to 10):** Majority baseline accuracy = **0.785**; default Logistic Regression validation F1 = **0.560**. Decision Tree training accuracy rises from **0.815** at `max_depth=1` to **0.957** at `max_depth=10` (overfitting), while validation F1 peaks at **`max_depth=6` (~0.545)**.
* **5-Fold Stratified Cross-Validation (Training Rows Only):**
  * **Logistic Regression (`C in {0.01, 0.1, 1, 10, 100}`):** Best at `C=100` with mean CV **F1 = 0.507 (std = 0.035)**.
  * **Random Forest (45 combinations, 225 fits):** Best at `max_depth=8, max_features=5, n_estimators=100` with mean CV **F1 = 0.434 (std = 0.060)**.
  * **Consistency:** Logistic Regression has nearly half the fold-to-fold standard deviation (`0.035` vs `0.060`), meaning its decision boundary is much less sensitive to sample fluctuations across small folds.

### Cost-Based Threshold Selection & Holdout Test Evaluation

Sweeping probability thresholds from `0.10` to `0.90` (step `0.05`) on validation data using `Cost = 1,200 * FN + 300 * FP` before touching the test set once:

| Model | Test Recall | Test F1 | Test Cost (INR) | Pass Criteria (`Cost <= 74,160`, `Recall >= 0.55`, `F1 >= 0.50`) |
| :--- | ---: | ---: | ---: | :--- |
| **No Action Baseline** | 0.000 | 0.000 | 123,600 | Reference baseline |
| **Offer Everybody Baseline** | 1.000 | 0.353 | 113,100 | Reference baseline |
| **Tuned Random Forest** | 0.718 | 0.609 | 54,600 | Pass |
| **Tuned Logistic Regression (Selected)** | **0.835** | **0.591** | **51,000** | **Pass (Selected)** |

**Model Selection Justification:** Tuned Logistic Regression was selected because it achieved the lowest validation cost and delivered a test cost of **INR 51,000** (saving **INR 72,600** vs. no action and **INR 3,600** vs. Random Forest). It also achieved **0.835 recall** and **0.591 F1**, comfortably clearing all three deployment bars (`Cost <= INR 74,160`, `Recall >= 0.55`, `F1 >= 0.50`) while maintaining lower cross-validation variance (`std = 0.035`).

### Model Explainability & Artifact Verification

* **Top 5 Random Forest Features:** `recency_days` (longer gaps since last recharge signal disengagement), `n_failed_6m` (repeated payment friction precedes churn), `tenure_months` (newer subscribers churn at higher rates), `support_tickets_6m` (unresolved service issues drive cancellations), and `n_success_6m` (consistent payment cadence indicates retention).
* **Logistic Regression Coefficient Signs:**
  * `recency_days` (**+**, positive): Longer time since last successful recharge increases churn odds.
  * `n_failed_6m` (**+**, positive): More failed payment attempts increase churn odds.
  * `tenure_months` (**-**, negative): Longer subscriber tenure decreases churn odds.
* **Serialization Check:** Reloading `outputs/churn_model.joblib` produces bit-identical probabilities to `outputs/test_scores.csv` (480 rows).

---

## Part C: Segments, Spend Model & Revenue at Risk

### K-Means Clustering (`K = 2..8`)

Standardized `tenure_months`, `hours_watched_per_week`, and `monthly_recharge_inr` across all 2,400 subscribers:

| K | Inertia | Silhouette Score |
| ---: | ---: | ---: |
| 2 | 3,728.2 | 0.420 |
| 3 | 2,813.0 | 0.346 |
| **4 (Chosen)** | **2,193.9** | **0.340** |
| 5 | 1,781.1 | 0.343 |
| 6 | 1,502.5 | 0.344 |
| 7 | 1,292.8 | 0.364 |
| 8 | 1,191.4 | 0.336 |

**Choice of `K = 4`:** `K = 4` captures the sharpest elbow inflection (inertia drops by `619.1` from `K=3` to `K=4` before flattening), maintains a stable silhouette score (`0.340`), and separates subscribers into four distinct, actionable personas rather than merging low-tenure churners with steady budget users.

### Segment Profiles & Manual Assignment Verification (`outputs/segments.csv`, 2,400 rows)

| Cluster ID | Segment Name | Size | Mean Tenure (mo) | Mean Hours/Wk | Mean Recharge (INR) | Churn Rate |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: |
| 0 | Casual Budget | 593 | 23.58 | 7.08 | 301.33 | 22.43% |
| 1 | Loyal Core | 543 | 34.16 | 22.24 | 559.73 | 13.44% |
| 2 | **Premium** (Highest Recharge) | 480 | 34.20 | 33.64 | **942.32** | 10.63% |
| 3 | **At-Risk** (Highest Churn) | 784 | 6.32 | 14.85 | 513.51 | **32.78%** |

* **Manual Assignment Check:** For a new subscriber with `tenure = 4`, `hours = 15`, `monthly_recharge = INR 520`, scaled Euclidean distances to centroids `0..3` are `[1.7083, 2.0937, 3.1170, 0.1529]`. Both manual nearest-centroid calculation and `kmeans.predict()` assign **Cluster 3 (`At-Risk`)**.

### Collinearity, Regularized Spend Regression & Coefficient Stability

* **Highly Correlated Pairs (`|r| > 0.90`):** `monthly_recharge_inr` & `monthly_price_inr` (`0.988`), `monthly_price_inr` & `channel_count` (`0.984`), `hours_watched_per_week` & `hd_hours_per_week` (`0.979`), `monthly_recharge_inr` & `channel_count` (`0.972`), `hours_watched_per_week` & `sports_hours_per_week` (`0.947`), `hours_watched_per_week` & `channels_watched` (`0.938`), `hd_hours_per_week` & `sports_hours_per_week` (`0.927`), and `hd_hours_per_week` & `channels_watched` (`0.921`).
* **Spend Model Comparison (`1,508` train / `378` test rows):**

| Model | Alpha | Test $R^2$ | Test RMSE (INR) | Test MAE (INR) |
| :--- | ---: | ---: | ---: | ---: |
| Linear Regression (OLS) | — | 0.9930 | 24.71 | 20.24 |
| **Ridge Regression (Selected for Scoring)** | **10.0** | **0.9928** | **25.07** | **20.42** |
| Lasso Regression | 1.0 | 0.9931 | 24.55 | 20.04 |

* **Lasso Feature Selection:** Lasso (`alpha=1.0`) shrinks redundant collinear features (`tenure_months`, `age`, `add_on_count`, `hours_watched_per_week`, `channels_watched`, `channel_count`) to `0.0` because their variance is already captured by `monthly_recharge_inr`, `monthly_price_inr`, and `hd_hours_per_week`.
* **Stability Test (5 x 80% Subsamples, Population Std `ddof=0`):** The standard deviation of the `hours_watched_per_week` coefficient drops from **1.95** under OLS Linear Regression to **1.42** under Ridge (`alpha=10.0`), demonstrating that L2 regularization dampens collinear coefficient variance so individual weights can be interpreted more reliably.

### Top 15 Revenue-at-Risk Priority List (`outputs/retention_priority.csv`)

Computing `revenue_at_risk_inr = churn_probability * predicted_next_recharge_inr` across all 480 test subscribers yields a top-15 priority queue in which **12 of 15 subscribers (80.0%) actually churned** (exceeding the `>= 9` threshold). *Note: This priority list is evaluated on holdout test subscribers whose actual April 2026 churn outcomes are already known.*

| Rank | Subscriber ID | Segment | Churn Prob | Predicted Recharge (INR) | Revenue at Risk (INR) | Churned |
| ---: | :--- | :--- | ---: | ---: | ---: | ---: |
| 1 | `TP00798` | Premium | 0.8972 | 973.97 | 873.87 | 1 |
| 2 | `TP02346` | Premium | 0.8505 | 1,011.03 | 859.90 | 1 |
| 3 | `TP00923` | Premium | 0.6638 | 1,291.23 | 857.16 | 1 |
| 4 | `TP00453` | At-Risk | 0.7187 | 1,029.46 | 739.91 | 1 |
| 5 | `TP02228` | Premium | 0.5793 | 1,186.86 | 687.55 | 1 |
| 6 | `TP00986` | At-Risk | 0.7354 | 906.84 | 666.90 | 1 |
| 7 | `TP01620` | At-Risk | 0.7327 | 893.77 | 654.86 | 1 |
| 8 | `TP02317` | Premium | 0.5610 | 1,114.82 | 625.41 | 1 |
| 9 | `TP00834` | At-Risk | 0.8175 | 733.66 | 599.74 | 1 |
| 10 | `TP00789` | Premium | 0.5558 | 1,071.22 | 595.42 | 0 |
| 11 | `TP01102` | Premium | 0.4577 | 1,280.34 | 586.05 | 1 |
| 12 | `TP00447` | At-Risk | 0.5430 | 1,051.98 | 571.27 | 0 |
| 13 | `TP01548` | Premium | 0.4344 | 1,310.68 | 569.30 | 0 |
| 14 | `TP01373` | Loyal Core | 0.8068 | 704.36 | 568.30 | 1 |
| 15 | `TP00437` | At-Risk | 0.7882 | 706.66 | 556.96 | 1 |

---

## Part D: Support & Retention Copilot

### 1. Reliable LLM Client (`call_llm` Demonstrations)

`call_llm` targets `openai/gpt-4o-mini`, switches to a live endpoint only when `LLM_MODE=live` (with zero hardcoded keys), fails fast on HTTP `400`/`401`/`404`, and retries HTTP `429` up to 3 times using exponential backoff (`0.05 * 2^n` seconds):

1. **Missing `Authorization` Header:** Raises `RuntimeError: HTTP 401 client error: {"error": {"message": "Missing or invalid Authorization header"}}`.
2. **Wrong Endpoint URL:** Raises `RuntimeError: HTTP 404 client error: {"error": {"message": "Not Found"}}`.
3. **Token Truncation (`max_tokens=3`):** Returns `text='I am'` with `finish_reason='length'`.
4. **Multi-Turn Conversation Memory (`"What is my name?"`):** Correctly recalls prior assistant/user context and replies `"Your name is Veeru."`.
5. **Rate-Limit Resilience (30 Sequential Calls):** Every 9th HTTP request returns `429`; automatic backoff recovers all **3** rate-limited calls across **33** total HTTP requests (`30` successes).

### 2. Ticket Classification (`outputs/ticket_classification.csv`, 146 Readable Tickets)

| Prompt Strategy | Valid Labels | Correct Predictions | Accuracy | 429 Retries Recovered |
| :--- | ---: | ---: | ---: | ---: |
| **Weak Prompt** | 0 / 146 | n/a | n/a | 18 |
| **Strong Zero-Shot** | 146 / 146 | 123 / 146 | 84.25% | 18 |
| **Few-Shot (13 Examples)** | **146 / 146** | **142 / 146** | **97.26%** | **18** |

* **Fixing the 4 Multi-Intent Tickets:** Each of the 4 misclassified tickets mentions two competing intents (e.g., a billing dispute paired with a cancellation threat); adding a deterministic priority tie-breaker rule in the system prompt (such as ranking `cancellation > billing > plan_change > signal`) and including two multi-intent boundary examples resolves the ambiguity.
* **When Chain-of-Thought Is Worth Its Extra Cost:** Chain-of-thought prompting is worthwhile on complex, multi-clause policy disputes or multi-step root-cause diagnostics where single-pass classification makes systematic reasoning errors, whereas simple single-intent ticket routing achieves `97.26%` accuracy without paying extra output-token latency.

### 3. Pydantic Validation & Structured Extraction (`outputs/ticket_extractions.jsonl`, 150 Tickets)

* **Hand-Made `TicketRecord` Validation Demonstrations:**
  1. `urgency="3"` -> coerced cleanly to integer `urgency=3` (`type=int`).
  2. `urgency=9` -> fails validation on field `'urgency'` with error type `'less_than_equal'`.
  3. `category="refund"` -> fails validation on field `'category'` with error type `'literal_error'`.
* **150-Ticket Extraction Pipeline (Up to 2 Validation-Error Retries):**
  * **First-pass valid:** `118` tickets (`32` first-attempt failures).
  * **Valid after retry:** `28` tickets.
  * **Flagged as `manual_review`:** `4` unrecoverable tickets (pipeline completes with zero crashes).
  * **HTTP 429 rate limits recovered:** `23`.

### 4. Policy RAG Assistant & Chunk-Size Comparison (`outputs/rag_eval.csv`, 16 Questions)

| Chunking Config | Total Chunks | Top-3 Answerable Recall (out of 12) | Answerable Top-1 Similarity | Unanswerable Top-1 Similarity |
| :--- | ---: | ---: | ---: | ---: |
| **Size 400, Overlap 60 (Primary)** | **13** | **12 / 12 (File Recall)** | **0.334 to 0.637** | **0.069, -0.047, 0.295, 0.304** |
| Size 200, Overlap 30 | 25 | 11 / 12 (Fact Recall) | — | — |

* **Similarity Rejection Threshold:** Setting cosine similarity threshold = **0.32** cleanly separates all 12 answerable questions (`>= 0.334`) from all 4 unanswerable questions (`<= 0.304`) with a **0.030** margin, returning `"I do not have enough information in the Tata Play policy documents to answer that question."` without invoking the LLM on out-of-scope queries.

### 5. Policy-Grounded Retention Briefs (`outputs/retention_briefs.jsonl`, 15 Briefs)

All 15 priority subscribers from `outputs/retention_priority.csv` were verified against SQLite (`tenure_months`, `failed_recharges_6m`) and `outputs/churn_model.joblib` (`recomputed_prob == saved_prob`), assigned to risk bands (`High >= 0.40`, `Medium >= 0.20`, `Low < 0.20`), and validated with `RetentionBrief`:
* **High risk + `>= 3` failed recharges** (e.g., `TP00798`, `TP02346`): *Auto-renew setup call and 7-day grace extension* (`retention_offers_policy.txt`).
* **High risk + `tenure >= 12` months** (e.g., `TP00923`, `TP02228`): *15% loyalty discount on the next three recharges* (`retention_offers_policy.txt`).
* **High risk + `tenure < 12` months** (e.g., `TP00453`): *Free add-on pack for 2 months* (`retention_offers_policy.txt`).

---

## Limitations and Next Steps

1. **Synthetic Data Distribution:** All subscriber, recharge, ticket, and policy records are synthetically generated; before production rollout, models and thresholds must be recalibrated on historical Tata Play CRM and billing logs.
2. **Single Observation Window:** Features are anchored to a single cutoff (`2026-03-31`) predicting a single churn month (`April 2026`), which cannot capture seasonal sports or festival recharge cycles; rolling multi-month backtesting should be added next.
3. **Deterministic Offline Mock LLM:** All Part D evaluations use `mock_llm.py` rather than a live foundation model, so real-world prompt latency, token costs, and paraphrase edge cases will need staging validation under `LLM_MODE=live`.
4. **Test-Set Priority List Evaluation:** The top-15 revenue-at-risk queue (`outputs/retention_priority.csv`) is constructed on holdout test subscribers whose actual churn outcomes are already known; in live operations, scoring runs on active unlabeled subscribers prior to billing renewal.
5. **Thin Policy Retrieval Margin (`0.030`):** The cosine similarity gap between the lowest answerable query (`0.334`) and highest unanswerable query (`0.304`) is narrow (`0.030`); adding hybrid BM25 + dense reranking or query expansion would widen rejection safety margins.
