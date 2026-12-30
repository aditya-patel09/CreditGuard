"""EDA, tuning, comparison, MLflow tracking, SHAP and model saving. Run: python train.py"""
import json, os, warnings
import joblib, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd, seaborn as sns, shap, mlflow
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    average_precision_score, brier_score_loss, confusion_matrix, precision_recall_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedKFold, train_test_split,
    cross_val_predict, cross_val_score)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
from creditguard.core import FEATURES, NUM, MODEL_PATH, preprocessor, calibrate

warnings.filterwarnings("ignore", category=FutureWarning)
SEED = 42
for d in ("models", "reports"):
    os.makedirs(d, exist_ok=True)

def save(name):
    plt.tight_layout(); plt.savefig(f"reports/{name}.png", dpi=110); plt.close()

df = pd.read_csv("data/hmeq.csv").drop_duplicates()
y, X = df["BAD"], df[FEATURES]

# Split first; EDA and all fitting use the training set only.
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
eda = X_tr.assign(BAD=y_tr)
eda.describe().T.to_csv("reports/eda_summary.csv")
eda.isna().mean().sort_values().plot.barh(title="Share of missing values"); save("missing")
sns.heatmap(eda[NUM + ["BAD"]].corr(), cmap="vlag", center=0); save("correlation")
eda[NUM].plot.box(subplots=True, layout=(2, 5), figsize=(14, 6)); save("outliers")
eda.BAD.value_counts().plot.bar(title="Class balance (1 = default)"); save("class_balance")

ratio = (y_tr == 0).sum() / (y_tr == 1).sum()
models = {
  "Logistic Regression": (LogisticRegression(class_weight="balanced", max_iter=3000), {"C": [0.1, 1, 10]}),
  "KNN": (KNeighborsClassifier(), {"n_neighbors": [5, 15, 31], "weights": ["uniform", "distance"]}),
  "Naive Bayes": (GaussianNB(), {"var_smoothing": [1e-9, 1e-5, 1e-2]}),
  "Decision Tree": (DecisionTreeClassifier(class_weight="balanced", random_state=SEED),
                    {"max_depth": [4, 6, 10], "min_samples_leaf": [5, 20]}),
  "Random Forest": (RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED),
                    {"max_depth": [10, None], "min_samples_leaf": [1, 3]}),
  "XGBoost": (XGBClassifier(n_estimators=300, scale_pos_weight=ratio, random_state=SEED, n_jobs=2),
              {"max_depth": [3, 5], "learning_rate": [0.03, 0.1], "subsample": [0.8, 1.0]}),
}
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("creditguard")
rows, fitted = [], {}
for name, (model, grid) in models.items():
    pipe = Pipeline([("prep", preprocessor()), ("model", model)])
    # GaussianNB has no class_weight, so it gets balanced sample weights instead.
    fit_args = {"model__sample_weight": compute_sample_weight("balanced", y_tr)} if name == "Naive Bayes" else {}
    search = GridSearchCV(pipe, {f"model__{k}": v for k, v in grid.items()}, scoring="roc_auc", cv=cv, n_jobs=-1)
    search.fit(X_tr, y_tr, **fit_args)
    best = search.best_estimator_
    oof = cross_val_predict(best, X_tr, y_tr, cv=cv, method="predict_proba", params=fit_args)[:, 1]
    p = np.clip(oof, 1e-6, 1 - 1e-6)
    cal = LogisticRegression().fit(np.log(p / (1 - p)).reshape(-1, 1), y_tr)
    prec, rec, thr = precision_recall_curve(y_tr, calibrate(cal, oof))
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-9)
    threshold = float(thr[f1[:-1].argmax()])
    prob = calibrate(cal, best.predict_proba(X_te)[:, 1])
    pred = prob >= threshold
    m = {"cv_roc_auc": search.best_score_, "accuracy": accuracy_score(y_te, pred),
         "precision": precision_score(y_te, pred), "recall": recall_score(y_te, pred),
         "f1": f1_score(y_te, pred), "roc_auc": roc_auc_score(y_te, prob),
         "pr_auc": average_precision_score(y_te, prob), "brier": brier_score_loss(y_te, prob),
         "threshold": threshold}
    cm = confusion_matrix(y_te, pred)
    sns.heatmap(cm, annot=True, fmt="d", cbar=False); plt.title(name)
    plt.xlabel("Predicted"); plt.ylabel("Actual")
    file = "cm_" + name.lower().replace(" ", "_"); save(file)
    with mlflow.start_run(run_name=name):
        mlflow.log_params(search.best_params_); mlflow.log_metrics(m)
        mlflow.log_artifact(f"reports/{file}.png")
    rows.append({"model": name, **m, "confusion": cm.tolist()})
    fitted[name] = (best, cal, threshold, search.best_params_)
    print(name, {k: round(v, 3) for k, v in m.items()}, cm.tolist(), flush=True)

# Model is chosen by cross-validation, never by test score.
chosen = max(rows, key=lambda r: r["cv_roc_auc"])["model"]
pipe, cal, threshold, params = fitted[chosen]

# Sensitivity check: DEBTINC missingness may reflect the data-collection process.
class_prep = Pipeline([("prep", preprocessor()), ("model", pipe[-1])])
without = cross_val_score(class_prep, X_tr.assign(DEBTINC=1.0), y_tr, cv=cv, scoring="roc_auc").mean()
missing_rates = y_tr.groupby(X_tr.DEBTINC.isna()).mean()

Z = pipe[:-1].transform(X_tr)
bundle = {"pipeline": pipe, "calibrator": cal, "threshold": threshold, "name": chosen,
          "background": shap.sample(Z, 100, random_state=SEED)}
joblib.dump(bundle, MODEL_PATH)

names = [n.split("__")[1] for n in pipe[0][-1].get_feature_names_out()]
if hasattr(pipe[-1], "get_booster") or hasattr(pipe[-1], "estimators_"):
    Zt = pipe[:-1].transform(X_te.iloc[:300])
    sv = shap.TreeExplainer(pipe[-1])(Zt).values
    sv = sv[:, :, 1] if sv.ndim == 3 else sv
    shap.summary_plot(sv, Zt, feature_names=names, show=False); save("shap_summary")

report = {"chosen": chosen, "best_params": params, "rows": len(df), "default_rate": float(y.mean()),
          "test_rows": len(y_te), "results": rows,
          "debtinc_check": {"cv_auc_without_debtinc": float(without),
                            "default_rate_if_present": float(missing_rates[False]),
                            "default_rate_if_missing": float(missing_rates[True])}}
json.dump(report, open("reports/metrics.json", "w"), indent=2)
X_te.head(20).to_csv("data/sample_batch.csv", index=False)
print("CHOSEN", chosen, params, report["debtinc_check"])
