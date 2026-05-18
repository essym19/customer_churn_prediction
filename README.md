# Customer Churn Prediction

## Overview

This project builds a machine learning model to predict customer churn — whether a customer is likely to stop using a service. Early identification of at-risk customers allows businesses to take proactive retention steps before losing them.

## Dataset

Two CSV files are used:

| File | Rows | Description |
|------|------|-------------|
| `customer_churn_dataset-training.csv` | ~440,000 | Used to train the model |
| `customer_churn_dataset-testing.csv` | ~64,000 | Used to evaluate the model |

### Features

| Feature | Description |
|---------|-------------|
| Age | Customer age |
| Gender | Male / Female (encoded as 0/1) |
| Tenure | Number of months as a customer |
| Usage Frequency | How often the service is used |
| Support Calls | Number of support calls made |
| Payment Delay | Days of payment delay |
| Subscription Type | Basic / Standard (encoded as 0/1) |
| Contract Length | Monthly / Quarterly / Annual (encoded as 0/1/2) |
| Total Spend | Total amount spent |
| Last Interaction | Days since last interaction |
| **Churn** | **Target variable — 1 = churned, 0 = retained** |

`CustomerID` was excluded from training as it carries no predictive signal.

## Approach

1. **Data cleaning** — one row with missing values was dropped from the training set.
2. **Encoding** — categorical columns (Gender, Subscription Type, Contract Length) were label-encoded to integers.
3. **Modelling** — a `RandomForestClassifier` with 100 trees was trained on the cleaned training data.
4. **Evaluation** — predictions were compared against the held-out test set using a classification report and confusion matrix.
5. **Bias investigation** — the model's prediction distribution and feature variances were inspected to diagnose issues.
6. **Oversampling** — `RandomOverSampler` from `imbalanced-learn` was applied to balance the training classes and retrain the model.

## Results

### Initial model

```
              precision    recall  f1-score   support

           0       0.98      0.06      0.11     33,881
           1       0.49      1.00      0.66     30,493

    accuracy                           0.50     64,374
```

The model achieved only **50% accuracy** because it predicted nearly every customer as churned (62,385 out of 64,374 predictions were class 1). Although recall for churn was perfect (1.00), recall for non-churn customers was only 0.06, meaning retained customers were almost never identified correctly.

### After oversampling

Applying `RandomOverSampler` to balance the training classes did not resolve the bias — the classification report remained the same, suggesting the root cause lies elsewhere (see conclusions below).

## Conclusions

- **Prediction bias is the primary problem.** The Random Forest model learned to predict churn for almost every customer, likely because the feature-label relationship in the training data generalises poorly to the test set.
- **The training set is slightly imbalanced** (56.7% churn vs 43.3% non-churn), but not severely enough to fully explain the extreme prediction skew.
- **Data leakage in the test set** — the Subscription Type encoding for the test set produced `NaN` values for some records (a "Premium" tier present in the test set but absent from the training set mapping). This corrupted a portion of the test features and likely degraded model performance.
- **Oversampling alone is not sufficient** when the underlying issue is a distribution mismatch between training and test data rather than simple class imbalance.

### Recommended next steps

- Fix the test-set encoding gap (handle unseen categories with a fallback or by aligning the encoding across both sets before splitting).
- Tune class weights (`class_weight='balanced'`) instead of, or in addition to, oversampling.
- Explore other algorithms (Gradient Boosting, Logistic Regression) to compare against Random Forest.
- Perform feature importance analysis to identify which variables drive churn most strongly.

