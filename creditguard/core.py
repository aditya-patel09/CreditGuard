"""Feature engineering, loading and inference shared by training, API and tests."""
import joblib, numpy as np, pandas as pd, shap
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUM = ["LOAN", "MORTDUE", "VALUE", "YOJ", "DEROG", "DELINQ", "CLAGE", "NINQ", "CLNO", "DEBTINC"]
CAT = ["REASON", "JOB"]
FEATURES = NUM + CAT
SKEWED = ["LOAN", "MORTDUE", "VALUE", "CLAGE", "DEBTINC"]  # counts are not clipped: rare values carry signal
MODEL_PATH = "models/creditguard.joblib"

class Engineer(BaseEstimator, TransformerMixin):
    """Winsorise (limits learned on training folds only) and add ratio features."""
    def fit(self, X, y=None):
        self.limits_ = {c: X[c].astype(float).quantile([0.01, 0.99]).tolist() for c in SKEWED}
        return self
    def transform(self, X):
        X = X[FEATURES].copy()
        X[NUM] = X[NUM].astype(float)
        X[CAT] = X[CAT].astype(object).where(X[CAT].notna(), np.nan)
        for c, (lo, hi) in self.limits_.items():
            X[c] = X[c].clip(lo, hi)
        value = X["VALUE"].where(X["VALUE"] > 0)
        X["LOAN_TO_VALUE"] = X["LOAN"] / value
        X["MORTGAGE_TO_VALUE"] = X["MORTDUE"] / value
        X["DEROG_PLUS_DELINQ"] = X["DEROG"] + X["DELINQ"]
        return X

def preprocessor():
    num = NUM + ["LOAN_TO_VALUE", "MORTGAGE_TO_VALUE", "DEROG_PLUS_DELINQ"]
    cols = ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True)),
                          ("scale", StandardScaler())]), num),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]), CAT)])
    return Pipeline([("engineer", Engineer()), ("columns", cols)])

def calibrate(calibrator, raw):
    p = np.clip(raw, 1e-6, 1 - 1e-6)
    return calibrator.predict_proba(np.log(p / (1 - p)).reshape(-1, 1))[:, 1]

def load(path=MODEL_PATH):
    return joblib.load(path)

def predict(bundle, df):
    missing = set(FEATURES) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    X = df[FEATURES].copy()
    X[NUM] = X[NUM].apply(pd.to_numeric)  # raises on non-numeric input
    risk = calibrate(bundle["calibrator"], bundle["pipeline"].predict_proba(X)[:, 1])
    return pd.DataFrame({"default_risk": risk,
                         "needs_review": risk >= bundle["threshold"]}, index=df.index)

def explain(bundle, df, top=8):
    """SHAP contributions for one row, on the uncalibrated model output."""
    prep, model = bundle["pipeline"][:-1], bundle["pipeline"][-1]
    x = prep.transform(df[FEATURES].astype({c: float for c in NUM}))
    if hasattr(model, "get_booster") or hasattr(model, "tree_"  ) or hasattr(model, "estimators_"):
        values = shap.TreeExplainer(model)(x).values
    else:
        f = lambda a: model.predict_proba(a)[:, 1]
        values = shap.Explainer(f, bundle["background"])(x).values
    values = values[0, :, 1] if values.ndim == 3 else values[0]
    names = [n.split("__")[1] for n in prep[0][-1].get_feature_names_out()]
    order = np.argsort(-np.abs(values))[:top]
    return [{"feature": names[i], "contribution": float(values[i])} for i in order]
