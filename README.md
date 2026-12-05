# Customer Churn Prediction & Class Imbalance Mitigation

## Project Overview
Beta Bank is experiencing monthly customer churn. Because acquiring new clients is significantly more costly than retaining existing ones, the objective of this project is to build a high-performance binary classification model to predict whether a customer will terminate their contract soon.

To meet the project criteria, the target model must achieve an **F1 score ≥ 0.59** on the unseen test dataset. Additionally, the **AUC-ROC** metric is evaluated across model iterations to gauge overall class discrimination capability.

---

## Technical Highlights & Methodology

* **Data Preparation & Preprocessing:**
  * Dropped irrelevant identifier features (`RowNumber`, `CustomerId`, `Surname`) to eliminate noise and prevent overfitting, and standardized column names to lowercase.
  * Imputed missing values in `tenure` using the median value to retain all 10,000 records without skewing feature distributions.
  * Separated features (`X`) and target (`exited`), followed by a stratified **60% Train (6,000 rows) / 20% Validation (2,000 rows) / 20% Test (2,000 rows)** split to preserve class proportions across all subsets.
  * Applied `OneHotEncoder(drop='first')` on categorical variables (`geography`, `gender`) and `StandardScaler` on numerical features, fitting the `ColumnTransformer` strictly on `X_train` before transforming `X_val` (and refitting on `X_train_val` prior to final `X_test` evaluation).

* **Class Imbalance Investigation:**
  * Identified a **~4:1 class imbalance** (`79.63%` retained vs. `20.37%` churned).
  * Trained an unadjusted `DecisionTreeClassifier` baseline without imbalance mitigation, achieving a Validation F1 score of `0.4871` and Validation ROC-AUC of `0.6780`.

* **Imbalance Handling & Hyperparameter Tuning (3 Approaches):**
  * Evaluated three imbalance mitigation strategies across `RandomForestClassifier` grids (`n_estimators` ∈ `[50, 100, 150]`, `max_depth` ∈ `[6, 8, 10, 12]`):
    1. **Class Weighting (`class_weight='balanced'`)**
    2. **Minority Upsampling (`repeat=4`)**
    3. **Majority Downsampling (`fraction=0.25`)**
  * **Top Configuration:** A **Class-Weighted Random Forest** (`n_estimators=100`, `max_depth=10`, `class_weight='balanced'`) achieved the highest Validation F1 score of **0.6385**.

* **Final Model Retraining & Test Evaluation:**
  * Refitted the preprocessor and winning Random Forest configuration on the combined Train + Validation dataset (8,000 rows) and evaluated on the isolated 2,000-row Test set.

---

## Dataset Overview
**Dataset source:** `/datasets/Churn.csv` (10,000 records, 14 original columns; 11 retained after dropping identifiers)

| Feature | Type | Description |
| :--- | :--- | :--- |
| `creditscore` | Quantitative (`int64`) | Customer credit score |
| `geography` | Categorical (`object`) | Country of residence (France, Spain, Germany) |
| `gender` | Categorical (`object`) | Customer gender |
| `age` | Quantitative (`int64`) | Customer age in years |
| `tenure` | Quantitative (`float64`) | Years as a bank client (missing values median-imputed) |
| `balance` | Quantitative (`float64`) | Account balance |
| `numofproducts` | Quantitative (`int64`) | Number of banking products used |
| `hascrcard` | Binary (`int64`) | Credit card holder status (`1` = Yes, `0` = No) |
| `isactivemember` | Binary (`int64`) | Active membership status (`1` = Yes, `0` = No) |
| `estimatedsalary` | Quantitative (`float64`) | Estimated annual salary |
| `exited` *(Target)* | Binary (`int64`) | Customer churn status (`1` = Churned, `0` = Retained) |

---

## Key Model Results & Metrics

| Model Approach | Validation F1 Score | Validation ROC-AUC | Test F1 Score | Test AUC-ROC |
| :--- | :---: | :---: | :---: | :---: |
| **Baseline Decision Tree (Unbalanced)** | `0.4871` | `0.6780` | — | — |
| **Tuned Random Forest (`class_weight='balanced'`, `n_estimators=100`, `max_depth=10`)** | **`0.6385`** | — | **`0.6259`** | **`0.8639`** |

**Final Outcome:** The tuned Class-Weighted Random Forest model achieved a **Test F1 Score of 0.6259** (exceeding the `0.59` project requirement) and a **Test AUC-ROC Score of 0.8639**, confirming strong class separation and predictive performance on unseen customer data.

---

## Project Structure

```text
├── main.ipynb            # Jupyter notebook with data prep, imbalance experiments, and test evaluation
├── README.md             # Project documentation and summary
└── /datasets/
    └── Churn.csv         # Beta Bank customer dataset
