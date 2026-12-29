# Car Price Regression and Email Campaign Classification

Two exploratory machine learning notebooks: predicting used-car selling price, and predicting
email campaign status.

**Headline result:** linear regression explains **39.3%** of test-set price variance. No email
model clearly beats always predicting the most common class.

## Problem setup

- **Car prices:** 4,340 rows before removing duplicates; target `selling_price`; features
  include year, kilometres driven, fuel, seller type, transmission and owner.
- **Email campaigns:** three-class target `Email_Status`; imbalanced (7,745 of 9,659 test
  rows are class 0).
- **Split:** 80/20 random split (`random_state=42`), with feature scaling fitted on training data.

## Architecture

```
CSV → drop missing values and duplicates → exploratory plots
        │
        ▼
one-hot encoding → train/test split → standard scaling
        │
        ├── car price:    linear regression
        └── email status: logistic regression, decision tree, random forest
```

## Results

### Car price (test split)

| Model | R² | Adjusted R² | RMSE |
|---|---|---|---|
| Linear regression | 0.393 | 0.381 | 442,305 |

Training R² is 0.449.

### Email status (test split, n = 9,659)

| Model | Accuracy | Weighted F1 | Macro F1 |
|---|---|---|---|
| Always predict class 0 (baseline) | 0.802 | n/a | n/a |
| Logistic regression | 0.811 | 0.757 | 0.38 |
| Decision tree | 0.713 | 0.721 | 0.41 |
| Random forest | 0.805 | 0.760 | 0.39 |

## Key findings

1. **A linear model is too simple for price:** it even predicts some negative prices.
2. **Email accuracy is misleading:** the minority classes are rarely identified.

## Repository layout

```
Cars_Reg_Model.ipynb      car price regression
Email_Class_Model.ipynb   email status classification
```

## Reproduce

The CSV files (`Car_Price.csv`, `data_email_campaign.csv`) are not included. Update the file
path in each notebook.

```bash
python -m venv .venv
source .venv/bin/activate
pip install pandas numpy matplotlib seaborn scikit-learn xgboost jupyter
jupyter notebook
```

## Limitations & future work

- Only one regression model is evaluated; try random forest and gradient boosting on a
  log-transformed price.
- Handle email class imbalance with class weights or resampling, and judge by macro F1.
