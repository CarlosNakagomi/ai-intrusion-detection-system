# AI Intrusion Detection System

Applied cybersecurity analytics project focused on detecting potentially malicious network behavior using supervised machine learning.  
This repository presents an end-to-end intrusion detection workflow, from data profiling and preprocessing to feature engineering, model training, and performance evaluation.

## Project Overview

This project explores how machine learning can support intrusion detection by learning patterns in network traffic and classifying records into attack/normal categories (or related target labels, depending on dataset version).  
The implementation emphasizes practical analytics decisions: data quality checks, feature relevance analysis, class imbalance handling, and model comparison, with **Random Forest** treated as the primary production candidate.

## Cybersecurity Context

Traditional rule-based detection can miss evolving attack behavior. This project demonstrates a complementary data-driven approach:

- Ingest and profile network security datasets.
- Identify anomalies and quality issues (missing values, duplicates, outliers).
- Engineer and select informative features for attack detection.
- Train and evaluate classification models for intrusion detection support.

The goal is to show an analyst/ML workflow that is relevant to SOC and threat-monitoring use cases, while remaining transparent about data and model limitations.

## Data & Scope

- **Domain:** Network intrusion / cybersecurity event classification
- **Dataset source:** `[Add dataset source and citation]`
- **Target variable:** Often represented as `label` (verify exact naming per notebook/dataset variant)
- **Data volume:** `[Add row/feature counts]`
- **Class distribution:** `[Add class balance summary]`

## Methodology

The notebooks implement a structured ML pipeline:

1. **Data loading and consolidation**  
   Load CSV/XLS sources and combine relevant files when needed.
2. **Data quality checks**  
   Missing value analysis, duplicate detection, and initial outlier review.
3. **Exploratory Data Analysis (EDA)**  
   Summary statistics and visual diagnostics to understand distributions and class behavior.
4. **Feature engineering and selection**  
   Statistical and model-based feature relevance techniques, including:
   - Chi-square
   - ANOVA
   - Mutual Information
   - ReliefF
   - Random Forest feature importance
5. **Dimensionality reduction / balancing**  
   PCA experiments and SMOTE for class imbalance handling.
6. **Model training and tuning**  
   Baseline and tuned models using `scikit-learn` (`GridSearchCV` where applicable).
7. **Evaluation and interpretation**  
   Classification report, confusion matrix, ROC-AUC analysis, and SHAP-based interpretation.

## Core Tools and Libraries

- **Python**
- **pandas**, **NumPy**
- **matplotlib**, **seaborn**
- **scikit-learn**
- **imbalanced-learn** (SMOTE)
- **SHAP**

## Machine Learning Models

- **Primary model:** Random Forest Classifier
- **Comparison model(s):** Logistic Regression (where included in notebooks)
- **Tuning approach:** Grid search and cross-validation for selected experiments

## Evaluation Metrics

Model quality is assessed with standard classification metrics:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion matrix

> Note: Final benchmark numbers should be copied directly from the latest validated notebook outputs.  
> Current placeholders are intentionally used to avoid overstating performance.

## Repository Structure

```text
ai-intrusion-detection-system/
├── notebooks/                 # Original + cleaned analysis notebooks
├── reports/                   # Original academic reports (.docx)
├── src/                       # Reusable Python modules (data/preprocess/model/eval)
├── outputs/
│   ├── figures/               # Plots and visual artifacts
│   └── metrics/               # Saved evaluation outputs
├── requirements.txt
├── .gitignore
└── README.md
```

If your current local layout differs, use this as the target portfolio structure.

## How to Run

1. Create and activate a Python virtual environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Generate synthetic demo data:
   ```bash
   python scripts/generate_synthetic_dataset.py
   ```
4. Train the synthetic demo model and export demo artifacts:
   ```bash
   python scripts/train_demo_model.py
   ```
5. Run the Streamlit portfolio dashboard:
   ```bash
   streamlit run app.py
   ```
6. Open notebooks in Jupyter and run in sequence, or execute reusable scripts from `src/` once extracted.
7. Update data paths to project-relative locations (avoid machine-specific absolute paths).

## Portfolio Highlights

- Demonstrates **applied cybersecurity analytics** rather than a toy ML example.
- Uses a full workflow: data QA, EDA, feature selection, modeling, and interpretation.
- Balances model performance with interpretability (SHAP + confusion matrix/ROC-AUC views).
- Shows practical handling of class imbalance and feature relevance for intrusion detection.
- Keeps Random Forest as a strong baseline/primary model for tabular security data.

## Future Improvements

- Finalize fully modular `src/` pipeline for reproducible training and evaluation.
- Add explicit experiment tracking (config files + saved metric artifacts).
- Add unit tests for preprocessing and feature pipeline steps.
- Add model persistence and a lightweight inference entry point.
- Validate and report final metrics on a fixed holdout/test protocol.

---

If you are reviewing this project for a data analyst / cybersecurity analyst role, focus on the end-to-end analytical rigor, reproducibility direction, and model evaluation discipline shown throughout the workflow.
