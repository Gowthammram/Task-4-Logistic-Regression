# Task 4: Binary Classification with Logistic Regression

**Elevate Labs AI & ML Internship**

> **Educational Disclaimer:** This project uses the Breast Cancer Wisconsin (Diagnostic) dataset strictly for **educational machine learning purposes**. It is not intended for clinical or medical diagnosis.

---

## Project Objective

Build, evaluate, and understand a binary classification workflow using **Logistic Regression** in Scikit-learn—covering stratified data splitting, leakage-free feature standardization via `Pipeline`, probability vs. class predictions, evaluation metrics (Confusion Matrix, Accuracy, Precision, Recall, F1-score, ROC-AUC), validation-based threshold tuning, and visualizations.

---

## Project Structure

```text
Task 4 — Logistic Regression/
├── logistic_regression.ipynb          # Complete step-by-step notebook (Phases 1–8)
├── plots/
│   ├── validation_evaluation.png      # Validation confusion matrix & ROC curve
│   ├── sigmoid_function.png           # Sigmoid S-curve with validation probabilities
│   ├── test_confusion_matrix.png      # Final test set confusion matrix heatmap
│   ├── test_roc_curve.png             # Final test set ROC curve & operating point
│   └── precision_recall_thresholds.png# Precision, recall & F1 across thresholds
├── requirements.txt                   # Exact Python package versions
├── README.md                          # Project documentation & interview Q&A
└── .gitignore                         # Ignores .venv, caches, and checkpoints
```

---

## Dataset

- **Source:** Built directly into Scikit-learn via `sklearn.datasets.load_breast_cancer()` (no external download required).
- **Samples:** `569` biopsies (`0` missing values)
- **Features:** `30` numerical `float64` measurements describing cell nuclei (`radius`, `texture`, `perimeter`, `area`, `smoothness`, `compactness`, `concavity`, `concave points`, `symmetry`, `fractal dimension` across `mean`, `error`, and `worst` values).
- **Target Classes:**
  - `0` — `malignant` (`212` samples, `37.26%`)
  - `1` — `benign` (`357` samples, `62.74%`)

---

## Environment Setup & Execution

1. **Create a Python 3.11 virtual environment:**
   ```powershell
   py -3.11 -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
2. **Install dependencies:**
   ```powershell
   python -m pip install -r requirements.txt
   ```
3. **Run the notebook:**
   Open `logistic_regression.ipynb` in VS Code (select the `.venv` Python 3.11 kernel) or execute it via Jupyter:
   ```powershell
   python -m jupyter nbconvert --to notebook --execute --inplace logistic_regression.ipynb
   ```

---

## Methodology & Data Leakage Prevention

- **Stratified 60 / 20 / 20 Split** (`random_state=42`):
  - **Train (`60%`, 341 samples):** `127` malignant, `214` benign (`62.76%` benign)
  - **Validation (`20%`, 114 samples):** `43` malignant, `71` benign (`62.28%` benign)
  - **Test (`20%`, 114 samples):** `42` malignant, `72` benign (`63.16%` benign)
- **Leakage-Free Standardization (`Pipeline`):**
  `StandardScaler` and `LogisticRegression(max_iter=1000, random_state=42)` are wrapped in a Scikit-learn `Pipeline`. The scaler is fit **only** on `X_train` and then applied (`transform`) to `X_val` and `X_test`.
- **Separate Validation & Test Usage:**
  Threshold experiments (`0.20` to `0.90`) were performed strictly on `X_val`. The selected threshold (`0.50`, maximizing validation F1-score) was then evaluated once on the untouched `X_test`.

---

## Results Summary

### Validation Set Threshold Comparison (`114` samples)

| Threshold | Accuracy | Precision (Benign=1) | Recall (Benign=1) | F1 (Benign=1) | Recall (Malignant=0) | Missed Malignant (FP) | False Alarms (FN) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.20 | 0.9737 | 0.9595 | 1.0000 | 0.9793 | 0.9302 | 3 | 0 |
| 0.40 | 0.9825 | 0.9726 | 1.0000 | 0.9861 | 0.9535 | 2 | 0 |
| **0.50 (Selected)** | **0.9912** | **0.9861** | **1.0000** | **0.9930** | **0.9767** | **1** | **0** |
| 0.60 | 0.9737 | 0.9857 | 0.9718 | 0.9787 | 0.9767 | 1 | 2 |
| 0.80 | 0.9561 | 0.9853 | 0.9437 | 0.9640 | 0.9767 | 1 | 4 |
| 0.90 | 0.9386 | 1.0000 | 0.9014 | 0.9481 | 1.0000 | 0 | 7 |

*Validation ROC-AUC:* **`0.9980`**

### Final Held-Out Test Set Evaluation (`114` samples, Threshold = `0.50`)

- **Accuracy:** `0.9825` (`112 / 114` correct)
- **Precision (`benign = 1`):** `0.9861` (`malignant = 0`: `0.9762`)
- **Recall (`benign = 1`):** `0.9861` (`malignant = 0`: `0.9762`)
- **F1-Score (`benign = 1`):** `0.9861` (`malignant = 0`: `0.9762`)
- **ROC-AUC:** `0.9950`
- **Confusion Matrix:** `[[41, 1], [1, 71]]` (`TN = 41`, `FP = 1`, `FN = 1`, `TP = 71`)

---

## Limitations of the Model

1. **Linear Decision Boundary:** Logistic Regression separates classes with a straight hyperplane ($w \cdot x + b = 0$) and cannot naturally model curved boundaries without feature engineering.
2. **Multicollinearity Sensitivity:** Correlated measurements (e.g., `mean radius`, `mean perimeter`, `mean area`) make individual feature coefficients harder to interpret in isolation.
3. **Requires Feature Scaling:** Large-scale features dominate optimization unless standardized first.
4. **Sensitivity to Outliers:** Extreme values can shift the decision boundary.
5. **Educational Scope Only:** `569` samples from a single dataset cannot replace clinical validation.

---

## Core Logistic Regression Interview Questions & Answers

*(Covering the eight foundational Logistic Regression interview topics for Task 4. If your internship handout specifies slightly different wording for any question, share them and we can tailor these directly.)*

### 1. What is Logistic Regression, and why is it used for classification instead of Linear Regression?
Logistic Regression is a supervised **binary classification** algorithm that predicts the probability of a sample belonging to class `1`. Linear Regression outputs unbounded numbers ($-\infty$ to $+\infty$) and is sensitive to outliers when fit to `0/1` targets, whereas Logistic Regression passes the linear score $z = w \cdot x + b$ through the **sigmoid function** so the output is always a valid probability between `0` and `1`.

### 2. How does the Sigmoid function work?
The sigmoid function is defined as $\sigma(z) = \frac{1}{1 + e^{-z}}$. It smoothly maps any real number $z$ into the range `(0, 1)`: large positive $z$ values map close to `1`, large negative $z$ values map close to `0`, and $z = 0$ maps to exactly `0.5`.

### 3. What is the difference between `predict_proba()` and `predict()` (predicted probability vs. predicted class)?
- `predict_proba()` returns continuous **probabilities** for each class (e.g., `[0.02, 0.98]`), representing the model's confidence.
- `predict()` converts that probability into a hard **class label** (`0` or `1`) by comparing $P(y=1)$ against a decision threshold (default `0.50`).

### 4. Why do we standardize features before Logistic Regression, and how do we prevent data leakage?
Standardization (`StandardScaler`) rescales features to `mean = 0` and `std = 1` so large-magnitude features (like `mean area`) do not dominate small-magnitude features (like `mean smoothness`), helping gradient optimization converge cleanly. To prevent **data leakage**, we fit `StandardScaler` **only on training data** (`X_train`)—ideally inside a Scikit-learn `Pipeline`—and only call `transform()` on validation and test sets.

### 5. What is a Confusion Matrix, and what do Precision and Recall measure?
A Confusion Matrix is a $2 \times 2$ table of `TN`, `FP`, `FN`, and `TP`:
- **Precision** $= \frac{TP}{TP + FP}$ answers: *Of all samples predicted positive, how many were truly positive?*
- **Recall** $= \frac{TP}{TP + FN}$ answers: *Of all actual positives, how many did the model catch?*
In medical diagnosis, recall for malignant cases is especially important because missing a cancer (`False Negative` for malignant) is far riskier than a false alarm.

### 6. What is the ROC curve and what does ROC-AUC tell us?
The **ROC (Receiver Operating Characteristic) curve** plots True Positive Rate (`Recall`) against False Positive Rate across all possible thresholds from `0` to `1`. **ROC-AUC** (Area Under the Curve) summarizes this curve in one number between `0.5` (random guessing) and `1.0` (perfect separation), measuring how well the model ranks positive cases higher than negative cases independent of any single threshold.

### 7. How does changing the decision threshold affect Precision and Recall?
Lowering the threshold for predicting class `1` makes the model predict `1` more often—increasing `Recall` for class `1` while usually decreasing `Precision` (more false positives). Raising the threshold makes predicting `1` stricter—increasing `Precision` while reducing `Recall`. We should choose the threshold on **validation data** based on the cost of each error, rather than tuning on the test set.

### 8. What are the main limitations of Logistic Regression?
It assumes a linear relationship between features and log-odds (so it struggles with complex non-linear patterns), is sensitive to multicollinearity among correlated features and outliers, requires feature scaling, and can underperform on complex unstructured data (images, text, audio) compared to tree-based ensembles or neural networks.
