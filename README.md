# Predicting Road Collision Severity in Great Britain (STATS19, 2019–2023)

An end-to-end, leak-free data science pipeline to predict police-reported road collision severity (**Fatal**, **Serious**, or **Slight**) from scene-level road, environmental, temporal, and location circumstances using the UK Department for Transport (DfT) **STATS19** open dataset.

---

## Project Overview

* **Dataset:** UK Department for Transport (DfT) Road Safety Data — Collisions (STATS19), 2019–2023 cohort (**519,991** validated collisions, **47** cleaned columns).
* **Target (`collision_severity`):**
  * **Fatal (Class 1):** 7,646 collisions (**1.47%**)
  * **Serious (Class 2):** 109,369 collisions (**21.03%**)
  * **Slight (Class 3):** 402,976 collisions (**77.50%**)
  * **Imbalance Ratio:** ~**53 : 14 : 1**
* **Guiding Question:** *Whether ML models are genuinely useful beyond raw accuracy on severely imbalanced crash data, where they fail, and how to explain them honestly without conflating prediction with causation.*

Because a majority-class ("Always Slight") baseline reaches **77.50% accuracy** while catching **0% of fatal collisions**, raw accuracy is disqualified as a selection metric. Models are evaluated using **Macro F1**, **Balanced Accuracy**, **per-class Recall/Precision**, **PR-AUC**, and **Fatal Lift**.

---

## Team & Roles

| Member | Ownership | Key Deliverable |
|---|---|---|
| **Shrinivas Bhong** | Data collection, validation & cleaning | [`01_data_collection_validation_and_cleaning.ipynb`](01_data_collection_validation_and_cleaning.ipynb), `data/processed/cleaned_collisions_2019_2023.parquet` |
| **Mayank Kumar** | Exploratory data analysis & statistical testing | [`02_exploratory_data_analysis.ipynb`](02_exploratory_data_analysis.ipynb), [`reports/eda_findings_summary.md`](reports/eda_findings_summary.md) |
| **Satyam Kumar** | Feature engineering, model training & pipeline serialization | [`03_feature_engineering_and_ml_models.ipynb`](03_feature_engineering_and_ml_models.ipynb), [`reports/ml_pipeline_summary.md`](reports/ml_pipeline_summary.md), `models/` |
| **Mainak Biswas** | Evaluation, imbalance experiments, SHAP explainability & demo | [`04_model_evaluation_imbalance_explainability.ipynb`](04_model_evaluation_imbalance_explainability.ipynb), [`reports/model_evaluation_report.md`](reports/model_evaluation_report.md), [`app/streamlit_app.py`](app/streamlit_app.py) |

---

## Pipeline Stages

### 1. Data Collection, Validation & Cleaning
* Filtered the raw STATS19 collisions CSV (1979–2023, >9.1M rows) to **2019–2023** for modern vehicle safety baselines and consistent CRASH injury-based reporting.
* Audited STATS19 sentinel codes (`-1` missing, `9` unknown), dropped 93 invalid-coordinate records, imputed 92 invalid speed limits using group medians, and parsed dates/times.
* Removed 20 post-hoc, duplicate, or unusable columns and exported `data/processed/cleaned_collisions_2019_2023.parquet`.

### 2. Exploratory Data Analysis
* Applied the **Denominator Rule**, comparing raw counts against conditional fatality rates $\Pr(\text{Fatal} \mid c)$ alongside $\chi^2$ tests and Cramér's $V$.
* Key findings:
  * **Kinetic Energy Scaling:** Fatal rate increases from **0.43%** at 20 mph to **3.95%** at 60 mph.
  * **Urban vs. Rural Gap:** Rural collisions have a **2.84%** fatal rate vs. **0.82%** in urban areas (~3.5× higher).
  * **Diurnal Commute Paradox:** 17:00 has peak volume (45,133 crashes, 1.05% fatal) while 03:00 has low volume (3,524 crashes, **4.26%** fatal).
  * **Unlit Darkness:** **4.90%** fatal rate vs. **1.20%** in daylight.

### 3. Feature Engineering & Model Training
* **Leakage Prevention:** Strictly excluded `number_of_casualties` (post-crash outcome), `police_force`, IDs, and raw date strings; performed stratified **80/20 train/test split** ($415,992 / 103,999$, `random_state=42`) *before* fitting any scalers or encoders.
* **25 Engineered Inputs:** Kinetic energy proxy $(\text{speed\_limit}/10)^2$, cyclical $\sin/\cos$ hour and month encodings, behavioral flags (`is_rush_hour`, `is_night_risk`, `is_weekend_night`, `single_vehicle_crash`), interactions (`speed_x_rural`, `high_speed_unlit`), coordinates, and one-hot encoded road/weather/lighting categories.
* **Trained Models:** Majority Baseline, Class-Balanced Logistic Regression, Class-Balanced Decision Tree, Balanced-Subsample Random Forest, and Sample-Weighted XGBoost, plus an out-of-time **2023 chronological holdout** check (macro F1 **0.365**, a limited check of out-of-time performance, not proof of absence of drift).

### 4. Evaluation, Imbalance Experiments & Explainability
* **Pre-registered Selection Rule:** Maximize **Macro F1** on an inner validation split subject to guard rails (**Fatal recall ≥ 0.50** and **Serious recall ≥ 0.30**).
* **Imbalance Comparison:** Benchmarked unweighted training, class/sample weights, random undersampling, and categorical-aware **SMOTENC** (applied strictly inside `fit` on training data via `imblearn` pipelines).
* **Explainability & Audit:** Single-field leakage probes (no leak; max single-field macro ROC-AUC = 0.589), permutation importance, TreeSHAP attributions, segment error analysis, and probability calibration/lift analysis.

---

## Key Holdout Results ($N = 103,999$)

| Model | Accuracy | Balanced Acc. | Macro F1 | Fatal Recall | Serious Recall |
|---|---:|---:|---:|---:|---:|
| Majority Baseline ("Always Slight") | 0.775 | 0.333 | 0.291 | 0.000 | 0.000 |
| Logistic Regression (`balanced`) | 0.519 | 0.505 | 0.345 | 0.653 | 0.282 |
| Decision Tree (`balanced`) | 0.493 | 0.483 | 0.335 | 0.600 | 0.306 |
| **Random Forest (`balanced_subsample`, selected)** | **0.552** | **0.497** | **0.362** | **0.555** | **0.322** |
| XGBoost (sample-weighted) | 0.525 | 0.513 | 0.354 | 0.637 | 0.322 |

* **Aggregate Ranking Value:** The top 5% of collisions ranked by the selected Random Forest's fatal score capture **25.9%** of all fatal collisions (**5.2× lift** over the 1.47% base rate).
* **Known Limitations:** Individual fatal precision is **4.5%** (~21 false alarms per true fatal call), and the model misses low-speed urban fatalities (e.g., pedestrian impacts) because casualty/impact-speed details are absent from the collision table. Feature attributions reflect statistical association, not causal effect.

---

## Repository Structure

```text
road-accident-severity-prediction/
├── 01_data_collection_validation_and_cleaning.ipynb
├── 02_exploratory_data_analysis.ipynb
├── 03_feature_engineering_and_ml_models.ipynb
├── 04_model_evaluation_imbalance_explainability.ipynb
├── app/
│   └── streamlit_app.py              # Interactive severity simulator & evaluation demo
├── data/
│   └── processed/
│       └── cleaned_collisions_2019_2023.parquet
├── models/
│   ├── best_model_pipeline.joblib    # Selected Random Forest end-to-end pipeline
│   ├── xgboost_pipeline.joblib       # Sample-weighted XGBoost pipeline
│   ├── test_holdout_with_predictions.parquet
│   ├── model_metadata.json
│   └── evaluation_summary.json
├── reports/
│   ├── eda_findings_summary.md
│   ├── ml_pipeline_summary.md
│   ├── model_evaluation_report.md
│   ├── evaluation/                   # Holdout/validation metrics, SHAP, leakage & error CSVs
│   └── figures/                      # fig1 through fig17 PNG visualizations
├── scripts/
│   └── build_evaluation_notebook.ipynb
├── src/
│   ├── __init__.py
│   └── features.py                   # Shared feature engineering & pipeline loader
└── requirements.txt
```

---

## Getting Started

### 1. Install Dependencies
```bash
git clone https://github.com/satyam4896/road-accident-severity-prediction.git
cd road-accident-severity-prediction
pip install -r requirements.txt
```

### 2. Run the Interactive Streamlit Demo
```bash
streamlit run app/streamlit_app.py
```

### 3. Run Inference on New Collision Records in Python

From the repository root, run `python -m examples.predict_example` for a synthetic input example. Run `python -m pytest tests -q` for feature-engineering checks. Serialized pipelines are sensitive to library versions; use the training environment's scikit-learn/joblib versions if loading raises a compatibility warning. Only load trusted serialized files.

```python
from src.features import load_pipeline

pipeline = load_pipeline("models/best_model_pipeline.joblib")
pred_class = pipeline.predict(df_new)         # 0: Fatal, 1: Serious, 2: Slight
pred_scores = pipeline.predict_proba(df_new)  # Class-weighted scores (use as ranks, not calibrated probabilities)
```

---

## Responsible Use Notice

This pipeline is intended for **academic analysis and aggregate road-safety research** only. It must **not** be used for automated emergency triage, insurance pricing, individual liability decisions, or punitive enforcement.

## Data Source & Licence

* UK Department for Transport — *Road Safety Data (STATS19)*, published under the **Open Government Licence**.
