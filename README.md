# CreditGuard – Explainable Loan Default Prediction

CreditGuard is an end-to-end machine learning application that predicts loan default risk using financial and credit history data. It provides risk estimates along with feature-level explanations to make model predictions more transparent.

## Live Demo

[Open CreditGuard](https://creditguard-ckh7.onrender.com/)

## Features

- Individual loan default risk prediction
- Batch prediction through CSV upload
- Comparison of six machine learning models
- Data preprocessing and feature engineering
- SHAP-based prediction explanations
- Experiment tracking using MLflow
- REST API built with FastAPI
- Interactive dashboard using Streamlit
- Docker-based deployment on Render

## Dataset

The project uses the HMEQ (Home Equity Loan) dataset, containing 5,960 loan records.

- Training and validation records: 4,768
- Testing records: 1,192
- Target variable: BAD
- Classification type: Binary classification

## Machine Learning Workflow

1. Data collection and exploratory data analysis
2. Missing value treatment
3. Categorical feature encoding
4. Feature engineering
5. Model training and hyperparameter tuning
6. Cross-validation and model selection
7. Model evaluation
8. SHAP explainability
9. Model deployment

## Model Performance

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 88.0% | 0.704 | 0.689 | 0.696 | 0.898 |
| KNN | 88.8% | 0.735 | 0.689 | 0.711 | 0.927 |
| Naive Bayes | 84.2% | 0.598 | 0.643 | 0.619 | 0.843 |
| Decision Tree | 86.7% | 0.679 | 0.639 | 0.658 | 0.884 |
| Random Forest | 90.7% | 0.745 | 0.811 | 0.777 | 0.961 |
| **XGBoost** | **91.9%** | **0.791** | **0.811** | **0.801** | **0.958** |

XGBoost was selected based on its highest cross-validation ROC-AUC of 0.965.

## Explainable AI

The project uses SHAP to explain individual model predictions. It shows which features contribute positively or negatively to the predicted default risk.

This helps users understand the model's behaviour instead of relying only on its final prediction.

## System Architecture

```mermaid
flowchart TD
    A[User] --> B[Streamlit Dashboard]
    B --> C[FastAPI Backend]
    C --> D[Data Preprocessing]
    D --> E[XGBoost Model]
    E --> F[Risk Prediction]
    E --> G[SHAP Explanation]
    F --> B
    G --> B
```

## Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | NumPy, Pandas |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn, XGBoost |
| Explainability | SHAP |
| Experiment Tracking | MLflow |
| Backend | FastAPI, Uvicorn |
| Frontend | Streamlit |
| Deployment | Docker, Render |
| Version Control | Git, GitHub |

## Project Structure

```text
CreditGuard/
├── creditguard/
├── models/
├── notebooks/
├── reports/
├── tests/
├── api.py
├── app.py
├── train.py
├── requirements.txt
├── Dockerfile
└── README.md
```

## Installation and Setup

Clone the repository:

```bash
git clone https://github.com/aditya-patel09/CreditGuard.git
cd CreditGuard
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the FastAPI backend:

```bash
uvicorn api:app --port 8000
```

Start the Streamlit dashboard in another terminal:

```bash
streamlit run app.py
```

Open the application:

```text
http://localhost:8501
```

## Docker Deployment

```bash
docker build -t creditguard .
docker run -p 10000:10000 -e PORT=10000 creditguard
```

## Limitations and Future Improvements

- The model is trained on historical loan data.
- Missing values may introduce dataset-specific biases.
- Further fairness evaluation and model monitoring are needed.
- SHAP explains model behaviour, not causal relationships.

This project is intended for educational purposes and does not make automated loan approval or rejection decisions. Use synthetic applicant data when testing the public demo.

## Author

**Aditya**

Mechanical Engineering, IIT Kharagpur

[GitHub Profile](https://github.com/aditya-patel09)
