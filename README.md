reditGuard — Explainable Loan Default Prediction
CreditGuard is an end-to-end machine learning project that estimates loan default risk from applicant and financial information. It combines a trained classification model, SHAP-based explanations, a FastAPI backend, and an interactive Streamlit dashboard.

The goal of this project is to explore how machine learning can support credit risk analysis while making model predictions easier to understand.

Live demo: creditguard-ckh7.onrender.com
Source code: github.com/aditya-patel09/CreditGuard
This is an educational portfolio project, not a production lending system. Use fictional or synthetic applicant information in the public demo. The application does not make loan approval or rejection decisions.

Features
- Compare six supervised machine learning models on the same dataset.
- Estimate default risk for an individual applicant.
- Upload a CSV file for batch predictions.
- Explain individual predictions using SHAP feature contributions.
- Compare model performance using classification metrics.
- Track model training experiments with MLflow.
- Serve predictions through FastAPI and interact with them through Streamlit.
- Run the application in a Docker container deployed on Render.
Dataset
The project uses the Home Equity (HMEQ) dataset, which contains 5,960 home equity loan records and a binary target indicating default or serious delinquency. Approximately 20% of the records belong to the positive class.
- Training and validation: 4,768 records
- Held-out test set: 1,192 records
- Target variable: BAD (0: paid, 1: default or serious delinquency)
Input features cover the loan amount, existing mortgage balance, property value, employment, credit history, and debt-to-income ratio.

Dataset references: SAS HMEQ documentation and HMEQ sample CSV.

The raw dataset is not bundled with the public deployment. To reproduce training, obtain the dataset separately from an authorized source and place it in the location expected by the training code.
Machine Learning Workflow
1. Load and explore data, inspect class imbalance, and analyse missing values.
2. Prepare numerical and categorical inputs, including engineered credit-risk features.
3. Train and compare candidate classification models using cross-validation.
4. Tune model parameters and select a classification threshold using training data.
5. Evaluate the chosen models on a separate held-out test set.
6. Save the trained pipeline and make predictions available through the API.
7. Use SHAP to display the features contributing to individual model scores.
Results
The model was selected using cross-validation ROC-AUC, not held-out test performance.
Model	CV ROC-AUC	Test Accuracy	Precision	Recall	F1-score	Test ROC-AUC
XGBoost (selected)	0.965	91.9%	0.791	0.811	0.801	0.958
Random Forest	0.961	90.7%	0.745	0.811	0.777	0.961
K-Nearest Neighbors	0.933	88.8%	0.735	0.689	0.711	0.927
Logistic Regression	0.910	88.0%	0.704	0.689	0.696	0.898
Decision Tree	0.882	86.7%	0.679	0.639	0.658	0.884
Naive Bayes	0.865	84.2%	0.598	0.643	0.619	0.843
XGBoost was selected because it had the highest cross-validation ROC-AUC. Random Forest achieved a slightly higher ROC-AUC on the held-out test set. XGBoost achieved the highest test accuracy and F1-score among the evaluated models.
XGBoost confusion matrix
Actual / Predicted	Non-default	Default
Non-default	903	51
Default	45	193
The selected model used a classification threshold of approximately 0.337.
Model interpretability
SHAP helps explain the contribution of each feature to the model's score for a particular applicant. A positive contribution increases the model score; a negative contribution decreases it. These contributions describe the model's behaviour, not causal effects.

One important finding was the relationship between debt-to-income missingness and the outcome: the observed default rate was 61.9% for records with missing DEBTINC and 8.7% for records where it was present. Removing this source of signal reduced cross-validation ROC-AUC from approximately 0.965 to 0.953. This is a potential dataset-specific shortcut that needs further investigation.
Architecture
```mermaid
flowchart LR
    A[Streamlit Dashboard] --> B[FastAPI]
    B --> C[Preprocessing Pipeline]
    C --> D[XGBoost Model]
    D --> E[Risk Estimate]
    D --> F[SHAP Explanation]
    E --> A
    F --> A
```
The dashboard and API run inside a Docker container. Streamlit handles the user interface, while FastAPI validates inputs and serves model predictions. The API stays internal to the container on port 8000, and the dashboard is exposed as the public web service.
Tech Stack
Area	Tools
Programming	Python
Data analysis	NumPy, Pandas, Matplotlib, Seaborn
Machine learning	Scikit-learn, XGBoost
Explainability	SHAP
Experiment tracking	MLflow
Backend	FastAPI, Uvicorn
Frontend	Streamlit
Model persistence	Joblib
Testing & deployment	Pytest, Docker, Render
Project Structure
CreditGuard/
├── creditguard/        # Core ML and inference code
├── models/            # Saved trained model
├── notebooks/         # Data exploration and experimentation
├── reports/           # Evaluation outputs
├── tests/             # Automated tests
├── train.py           # Training entry point
├── api.py             # FastAPI application
├── app.py             # Streamlit dashboard
├── Dockerfile
├── requirements.txt
└── README.md
Run Locally
The model was trained using Python 3.13. Using a matching environment is recommended for loading the saved model.
git clone https://github.com/aditya-patel09/CreditGuard.git
cd CreditGuard
python -m venv .venv
Activate the environment:
# Windows Command Prompt
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
Install dependencies:
pip install -r requirements.txt
Start the backend:
python -m uvicorn api:app --host 127.0.0.1 --port 8000
Start the dashboard in a second terminal with the same environment activated:
streamlit run app.py
Open the dashboard at http://localhost:8501 and API documentation at http://localhost:8000/docs.
API
Method	Endpoint	Purpose
POST	/predict	Estimate risk and return a SHAP explanation for one applicant
POST	/predict/batch	Process multiple applicants from an uploaded CSV
Retrain the Model
After obtaining the dataset and placing it in the expected location:
python train.py
To view local experiment tracking runs after training:
mlflow ui --backend-store-uri sqlite:///mlflow.db
Run automated tests:
pytest -q
Run with Docker
docker build -t creditguard .
docker run --rm -p 10000:10000 -e PORT=10000 creditguard
Open http://localhost:10000. The deployed container uses the saved model rather than retraining during startup.
Limitations and Future Improvements
- The dataset is historical and does not include a temporal validation split. Performance on current applicants is unknown.
- Missing debt-to-income values may encode a data collection pattern that does not generalize.
- Cross-validation metrics may be optimistic because hyperparameter tuning, calibration and threshold selection share folds.
- A full fairness audit, authentication, continuous model monitoring and production-grade security have not been implemented.
- SHAP explains model contributions rather than proving causality.
Future work includes nested cross-validation, testing on newer data, fairness evaluation and production model monitoring.
