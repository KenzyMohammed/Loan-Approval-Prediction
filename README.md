# Loan Approval Prediction

## Project Overview
This project predicts whether a loan application will be **approved** or **rejected** based on applicant and financial information.  
It demonstrates handling **imbalanced data**, **feature preprocessing**, and evaluating machine learning models beyond accuracy.

**Dataset:** [Loan Approval Prediction Dataset (Kaggle)]
( https://www.kaggle.com/datasets/architsharma01/loan-approval-prediction-dataset?resource=download )  

**Tools & Libraries:**  
- Python  
- Pandas  
- scikit-learn  
- imbalanced-learn (SMOTE)  
- Matplotlib & Seaborn  

---

## Dataset Description
The dataset contains the following columns:

| Column | Description | Type / Notes |
|--------|-------------|--------------|
| `loan_id` | Unique identifier | Drop for modeling |
| `no_of_dependents` | Number of dependents | Numeric |
| `education` | Graduate / Not Graduate | Categorical → One-hot encoding |
| `self_employed` | Yes / No | Categorical → One-hot encoding |
| `income_annum` | Annual income | Numeric → Standardization |
| `loan_amount` | Loan amount requested | Numeric → Standardization |
| `loan_term` | Loan term in years | Numeric → Standardization |
| `cibil_score` | Credit score | Numeric → Standardization |
| `residential_assets_value` | Value of residential assets | Numeric → Standardization |
| `commercial_assets_value` | Value of commercial assets | Numeric → Standardization |
| `luxury_assets_value` | Value of luxury assets | Numeric → Standardization |
| `bank_asset_value` | Value of bank assets | Numeric → Standardization |
| `loan_status` | Target variable | Label encoded: Approved=0, Rejected=1 |

---

## Data Preprocessing
1. Removed `loan_id` column.  
2. One-hot encoding for `education` and `self_employed`.  
3. Standardization for numeric columns.  
4. Addressed class imbalance using **SMOTE** on the training set only.  

---

## Train-Test Split
- 80% training, 20% test  
- `stratify=y` used to preserve class ratios in both sets.

---

## Modeling
### Logistic Regression
- **Pros:** Simple, interpretable  
- **Cons:** Slightly weaker at detecting rejected loans  

### Decision Tree
- **Pros:** High accuracy, captures non-linear relationships  
- **Cons:** Potential overfitting — cross-validation recommended  

**Evaluation Metrics:** Precision, Recall, F1-score, Accuracy  

---

## Results / Insights

| Model | Accuracy | Strengths | Weaknesses |
|-------|----------|-----------|------------|
| Logistic Regression | 93% | Simple, interpretable, balanced performance | Slightly weaker at catching rejected loans |
| Decision Tree | 98% | Excellent accuracy, captures non-linear relationships | Possible overfitting — verify with cross-validation |

**Key Takeaways:**
- Decision Tree achieves higher accuracy but may overfit.  
- Logistic Regression is interpretable and reliable for understanding feature impacts.  
- SMOTE improved detection of the minority class (Rejected loans).  

---

## Author
Kenzy Mohammed
Machine Learning | Data Science Enthusiast
Gmail: kenzy.m.shehate@gmail.com 

---