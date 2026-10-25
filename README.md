# Loan Approval Prediction: Credit-Risk Model Benchmarking

Predicts whether a loan application will be approved, using applicant and loan details. The notebook covers exploratory data analysis, then benchmarks three ensemble classifiers: **CatBoost**, **AdaBoost** and **Random Forest**.

## Dataset

[Loan Approval Classification Dataset](https://www.kaggle.com/datasets/taweilo/loan-approval-classification-data) on Kaggle: 45,000 applications and 14 columns, including age, income, education, employment experience, home ownership, loan amount, loan intent, interest rate, credit score, credit history length and previous loan defaults. The target is `loan_status` (1 = approved). The dataset has no missing values or duplicate rows.

The data is not included in this repository. Download `loan_data.csv` from Kaggle and place it next to the notebook.

## Results

CatBoost and AdaBoost were evaluated with **5-fold stratified cross-validation** (mean ± std across folds):

| Model    | Accuracy        | Precision       | Recall          | F1              |
|----------|-----------------|-----------------|-----------------|-----------------|
| CatBoost | 0.931 ± 0.003   | 0.893 ± 0.011   | 0.785 ± 0.008   | 0.835 ± 0.008   |
| AdaBoost | 0.911 ± 0.002   | 0.828 ± 0.010   | 0.755 ± 0.012   | 0.790 ± 0.006   |

On a single 80/20 hold-out split, Random Forest reached 0.871 accuracy and 0.744 F1, with ROC AUC 0.953 against CatBoost's 0.959.

Only about 22% of applications are approved, so F1 and recall are more informative than accuracy here.

<p align="center">
  <img src="images/catboost_evaluation.png" width="760" alt="CatBoost feature importances, confusion matrix, ROC and precision-recall curves">
</p>

<p align="center">
  <img src="images/roc_comparison.png" width="460" alt="ROC curve comparison of CatBoost and Random Forest">
</p>

**Key finding:** whether the applicant has previous loan defaults on file is by far the strongest predictor, followed by loan amount as a percentage of income and income itself.

## Notebook structure

1. **EDA:** data inspection, missing and duplicate checks, univariate and bivariate plots, correlation analysis
2. **CatBoost:** training, evaluation plots and 5-fold stratified cross-validation
3. **AdaBoost:** training, evaluation plots and 5-fold stratified cross-validation
4. **Random Forest:** training, evaluation plots and comparison against CatBoost
5. **Prediction demo:** enter applicant details and get an approval prediction
6. **Export:** saves the CatBoost model and encoders for deployment as a Streamlit app

## Running it

```bash
pip install -r requirements.txt
jupyter notebook Loan_Approval_Prediction_Final.ipynb
```

The notebook also runs as-is in Google Colab.
