# CreditGuard: explainable loan default prediction
Estimates default risk for home equity loans to support human review. It makes no lending decisions.

**Data:** HMEQ, 5,960 real home equity loans, 20% defaults (`BAD=1`). Origin: creditriskanalytics.net (Baesens et al.). OpenML lists a copy as CC0; this file came from github.com/heinerlehr/hmeq_loan_prediction.

## Run
    python -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    python train.py
    uvicorn api:app --port 8000      # docs at /docs
    streamlit run app.py             # second terminal, port 8501
    pytest -q
    mlflow ui --backend-store-uri sqlite:///mlflow.db
Docker: `docker build -t creditguard . && docker run -p 8000:8000 -p 8501:8501 creditguard`

## Method
- 80/20 stratified split before EDA and fitting. Clipping, imputation (with missing flags), scaling and one-hot encoding live inside the pipeline, so each CV fold fits its own.
- Features: loan/value, mortgage/value, derogatory + delinquent count.
- Imbalance: class weights (XGBoost `scale_pos_weight`, sample weights for Naive Bayes; KNN relies on the tuned threshold).
- 5-fold grid search on ROC-AUC. Platt calibration and the F1-optimal threshold use out-of-fold training predictions only.
- Model chosen by CV score, not test score.

## Results (held-out test, 1,192 rows)
| Model | CV AUC | Acc | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| Logistic Regression | 0.910 | 0.880 | 0.704 | 0.689 | 0.696 | 0.898 |
| KNN | 0.933 | 0.888 | 0.735 | 0.689 | 0.711 | 0.927 |
| Naive Bayes | 0.865 | 0.842 | 0.598 | 0.643 | 0.619 | 0.843 |
| Decision Tree | 0.882 | 0.867 | 0.679 | 0.639 | 0.658 | 0.884 |
| Random Forest | 0.961 | 0.907 | 0.745 | 0.811 | 0.777 | 0.961 |
| XGBoost | 0.965 | 0.919 | 0.791 | 0.811 | 0.801 | 0.958 |

**XGBoost** was selected. Confusion matrix: TN 903, FP 51, FN 45, TP 193.

## Interview points
- **DEBTINC caveat:** default rate is 61.9% when it is missing and 8.7% when present. This may reflect how the data was collected. CV AUC with the column neutralised (value and missing flag) is 0.953, against 0.965.
- SHAP values explain the uncalibrated model output (log-odds for XGBoost). They are not causal and do not add up to the displayed probability.

## Limitations
- One old US dataset with no dates, so no out-of-time validation or drift check. Not valid for other markets or loan types.
- No fairness audit (no protected attributes available), which is required before any real use.
- Hyperparameters, calibration and threshold share the same folds (no nested CV), so CV figures are slightly optimistic.
- No authentication, rate limiting or monitoring.
- Only load model files you trained yourself (joblib can execute code).
