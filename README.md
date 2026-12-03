# Credit Risk Predictor (Explainable ML with XGBoost & SHAP)

An end-to-end Machine Learning classification project that predicts loan default risk (`loan_status`) using leakage-safe **scikit-learn Pipelines**, **XGBoost**, **RandomizedSearchCV** hyperparameter tuning, and **SHAP** for model explainability.

## Dataset Overview
- **Source file:** `dataset.csv` (`32,581` raw rows × `12` columns → `31,522` rows after cleaning)
- **Target (`loan_status`):** Imbalanced binary classification — `0` Non-Default (`78.18%`) vs. `1` Default (`21.82%`)
- **Numeric Features (7):** `person_age`, `person_income`, `person_emp_length`, `loan_amnt`, `loan_int_rate`, `loan_percent_income`, `cb_person_cred_hist_length`
- **Categorical Features (4):** `person_home_ownership`, `loan_intent`, `loan_grade`, `cb_person_default_on_file`

### Data Cleaning & Outlier Removal
- Removed duplicate rows and unrealistic records (`person_age` outside `18–100`, such as ages up to `144`; `person_emp_length > person_age`, such as `123` years of employment; and `loan_amnt <= 0`).
- Handled missing values (`3,116` in `loan_int_rate`, `895` in `person_emp_length`) inside the preprocessing pipeline to prevent data leakage.

## Machine Learning Pipeline
1. **Stratified Split:** 80/20 train/test split (`stratify=y`, `random_state=42`, `6,305` hold-out test records).
2. **Preprocessing (`ColumnTransformer` + `Pipeline`):**
   - Numeric features: `SimpleImputer(strategy="median")` (plus `StandardScaler()` for Logistic Regression).
   - Categorical features: `SimpleImputer(strategy="constant", fill_value="Missing")` + `OneHotEncoder(handle_unknown="ignore")`, expanding inputs to `26` model features.
3. **Class Imbalance Handling:** Used `class_weight="balanced"` for Logistic Regression and `scale_pos_weight = neg / pos` (`~3.63`) for XGBoost.
4. **Hyperparameter Tuning:** Tuned XGBoost with `RandomizedSearchCV` (`150` candidates × 3-fold Stratified CV = `450` fits) optimizing `average_precision` (PR-AUC), reaching a best CV Average Precision of **`0.9016`** (`n_estimators=423`, `max_depth=6`, `min_child_weight=3`, `subsample≈0.95`, `colsample_bytree≈0.91`, `gamma≈1.10`).
5. **Explainable AI (SHAP):** Extracted the trained `XGBClassifier` and transformed test matrix (`6,305 × 26`) from the pipeline and computed feature attributions with `shap.TreeExplainer` and `shap.summary_plot`.

## Model Performance

### 3-Fold Stratified Cross-Validation (Train Set)
| Model | ROC-AUC | Accuracy | Precision | Recall | F1-Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.8704 | 81.13% | 54.41% | 77.87% | 0.6406 |
| **XGBoost (Baseline)** | **0.9465** | **93.47%** | **96.10%** | **72.71%** | **0.8278** |

### Final Tuned XGBoost (Hold-Out Test Set, `n = 6,305`)
| Class | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `0` (Non-Default) | 0.94 | 0.96 | 0.95 | 4,943 |
| `1` (Default) | 0.84 | 0.80 | 0.82 | 1,362 |
| **Overall / Default Metrics** | **84.36%** | **79.59%** | **0.8190** | **Accuracy: 92.40%** |

Tuning with `scale_pos_weight` and `average_precision` boosted default **Recall** from `72.71%` to **`79.59%`**, catching significantly more high-risk borrowers while keeping overall accuracy at `92.40%`.

## Quick Inference Example
```python
import joblib
import pandas as pd

model = joblib.load("credit_risk_model.pkl")

applicant = pd.DataFrame([{
    "person_age": 26,
    "person_income": 55000,
    "person_home_ownership": "RENT",
    "person_emp_length": 4.0,
    "loan_intent": "PERSONAL",
    "loan_grade": "C",
    "loan_amnt": 12000,
    "loan_int_rate": 13.5,
    "loan_percent_income": 0.22,
    "cb_person_default_on_file": "N",
    "cb_person_cred_hist_length": 4,
}])

pred = model.predict(applicant)[0]
prob = model.predict_proba(applicant)[0, 1]
print(f"Default Prediction: {pred} (Risk Probability: {prob:.2%})")
```

## Run Locally
```bash
pip install numpy pandas matplotlib seaborn scikit-learn scipy xgboost shap joblib
```
Place `dataset.csv` in the project directory and run the Jupyter notebook to reproduce training, evaluation plots (Confusion Matrix, Precision-Recall Curve, SHAP Summary Plot), and export `credit_risk_model.pkl`.

## Tech Stack
- **ML & Modeling:** `scikit-learn`, `xgboost`, `scipy`, `joblib`
- **Explainability:** `shap` (`TreeExplainer`)
- **Data & Visualization:** `pandas`, `numpy`, `matplotlib`, `seaborn`
