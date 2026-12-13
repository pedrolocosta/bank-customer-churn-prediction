# Bank Customer Churn Prediction

**Binary classification | Python | scikit-learn | TripleTen MBA — Sprints 10 and 12**

## Project overview

This project predicts whether a bank customer is likely to leave, with the aim of helping prioritize customer-retention efforts. **The Sprint 12 version extends the Sprint 10 project** by systematically testing feature-engineering and preprocessing alternatives, comparing class-balancing methods, and recording model selection across multiple prepared datasets.

**Goal:** exceed a held-out test **F1-score of 0.59**. Accuracy and ROC-AUC provide additional context; the confusion matrix supports interpretation of classification errors. This is an educational model evaluation, not a deployed retention system.

## Dataset

- **10,000** customer records, **14** original columns.
- Target: `exited` (0 = stayed; 1 = left).
- Stayed: **7,963 (79.63%)**; left: **2,037 (20.37%)**.
- **909** missing entries in `tenure`, imputed with the **training-set median** after splitting.
- Identification columns are excluded from modeling; `customer_id` is retained only for record identification during cleaning.

The file is committed at [`datasets/Churn.csv`](datasets/Churn.csv).

## What's new in Sprint 12?

| Area | Sprint 12 extension |
|---|---|
| Controlled experiments | Evaluate the effects of preprocessing changes using validation metrics rather than assuming a transformation helps. |
| Feature engineering | Test polynomial and interaction features against the original feature set. |
| Categorical representation | Compare one-hot encoding and ordinal encoding; also test treating `num_of_products` as a category. |
| Feature scaling | Compare scaled variants using `StandardScaler` fitted on training data. |
| Class imbalance | Compare original training data, `RandomOverSampler`, `RandomUnderSampler`, and balanced class weights. Sampling is **training-only**. |
| Experiment tracking | Use a dataset catalog linking each feature variant, target, validation/test split, encoding, scaling and sampling configuration. |
| Model selection | Compare Logistic Regression and Random Forest configurations, selecting the highest validation F1-score. |
| Feature selection | Not repeated in this version; no improvement is claimed from feature removal. |

Evaluation tables report accuracy, F1-score and ROC-AUC consistently throughout the experiments and final test. F1-score is the primary selection metric and captures the balance between precision and recall without reporting them separately.

The notebook intentionally explores multiple configurations; it is an experimental comparison rather than a single production preprocessing pipeline.

## Methodology

1. Inspect 10,000 records, missing data, duplicates, features and churn imbalance.
2. Clean column names; remove `RowNumber` and `Surname`; exclude `customer_id` and target from model features.
3. Split with stratification and `random_state=67`: **60% training**, **20% validation**, **20% test**.
4. Impute `tenure` from the training-set median; develop baseline, polynomial, encoding and scaled variants.
5. Apply resampling only to training datasets; compare these with original and class-weighted alternatives.
6. Evaluate Logistic Regression and Random Forest by F1-score on the validation set; use accuracy and ROC-AUC as supporting metrics.
7. Evaluate the selected configuration once on the held-out test set.

## Best validation results — Sprint 12

| Model | Best feature configuration | Accuracy | F1-score | ROC-AUC |
|---|---|---:|---:|---:|
| Logistic Regression | Polynomial features, OHE, products as categorical, scaling, balanced class weights (`C=0.01`) | 0.773 | 0.574 | 0.831 |
| **Random Forest** | Original features, OHE, products as categorical, scaling, balanced class weights | **0.851** | **0.635** | **0.849** |

The selected Random Forest uses:

```python
RandomForestClassifier(
    n_estimators=100,
    max_depth=None,
    min_samples_leaf=1,
    class_weight="balanced",
    random_state=67,
)
```

Its exact input variant is `X_train_b_ohe_cf_nop_scal` (13 features). This is a **scaled** configuration in the experiment, although tree-based models do not ordinarily require feature scaling. The winning configuration used the original class distribution with class weights, **not** resampling. Hyperparameter tuning did not improve on the best previously tested configuration.

## Final held-out test — Sprint 12

| Metric | Result |
|---|---:|
| Accuracy | 0.852 |
| **F1-score** | **0.634** |
| ROC-AUC | 0.868 |

**Confusion matrix** (rows = actual, columns = predicted):

| | Predicted stayed | Predicted left |
|---|---:|---:|
| Actually stayed | 1,448 | 144 |
| Actually left | 152 | 256 |

The model identified **256 out of 408** churned customers (62.7%) and missed **152**. Of the 400 customers flagged as potential churn cases, 256 (64.0%) actually left. These percentages are derived from the confusion matrix, not separately calculated metrics in the current notebook. The test **F1-score of 0.634 exceeds the 0.59 objective**. These figures are taken from the committed notebook outputs; they are not independently reproduced execution results or a guarantee of future performance.

## Interpretation

The experiments show that a more complex representation does not automatically produce a better classifier. Polynomial features improved the best Logistic Regression configuration, but the selected Random Forest performed best with the original feature set and class weighting. Before use in a real bank, validate on new data, study retention costs and classification thresholds, assess segment-level outcomes, and monitor data and model drift.

## Repository contents

```text
bank-customer-churn-prediction/
├── datasets/
│   └── Churn.csv
├── notebook.ipynb       # Sprint 12 analysis and saved results
├── requirements.txt
├── .gitignore
└── README.md
```

## Run locally (Anaconda + VS Code)

```bash
git clone https://github.com/pedrolocosta/bank-customer-churn-prediction.git
cd bank-customer-churn-prediction
conda create -n bank-churn python=3.12 -y
conda activate bank-churn
python -m pip install -r requirements.txt
python -m ipykernel install --user --name bank-churn --display-name "Python (bank-churn)"
```

Open `notebook.ipynb` in VS Code, choose the **Python (bank-churn)** kernel and run cells in order. The dataset is **included**, so no external download is necessary.

**Environment note:** the saved notebook metadata reports Python 3.12.10. Dependency entries are compatibility ranges, **not** an exact environment lockfile; package-version differences can change model outputs. The saved notebook kernel label may refer to a local `.venv`, but the Conda setup above is supported.

## Tools and techniques

Python, pandas, NumPy, Matplotlib, scikit-learn, imbalanced-learn, Jupyter Notebook, Anaconda, VS Code; data cleaning, stratified sampling, class imbalance, feature engineering, encoding, scaling, model selection, F1-score, ROC-AUC.

## Author

**Pedro Oliveira Costa** — Data Science & Machine Learning Portfolio

[GitHub](https://github.com/pedrolocosta) · [LinkedIn](https://www.linkedin.com/in/pedrolocosta/) · [OCAI Engineering](https://ocaiengineering.com/)

*Educational project developed during the TripleTen MBA in Artificial Intelligence & Data Science (Sprints 10 and 12).*
