import pandas as pd, pytest
from fastapi.testclient import TestClient
from api import app, bundle
from creditguard.core import FEATURES, Engineer, predict

client = TestClient(app)
sample = pd.read_csv("data/sample_batch.csv")

def test_predictions_are_probabilities():
    assert predict(bundle, sample).default_risk.between(0, 1).all()

def test_missing_column_rejected():
    with pytest.raises(ValueError):
        predict(bundle, sample.drop(columns="LOAN"))

def test_clip_limits_come_from_fit_data_only():
    e = Engineer().fit(sample)
    big = sample.head(1).assign(LOAN=1e12)
    assert e.transform(big).LOAN.iloc[0] == e.limits_["LOAN"][1]

def test_single_with_missing_values():
    r = client.post("/predict", json={"LOAN": 10000})
    assert r.status_code == 200 and r.json()["explanation"]

def test_invalid_input():
    assert client.post("/predict", json={"LOAN": -1}).status_code == 422

def test_batch_and_bad_batch():
    csv = sample[FEATURES].to_csv(index=False)
    r = client.post("/predict/batch", files={"file": ("a.csv", csv)})
    assert len(r.json()["rows"]) == len(sample)
    assert client.post("/predict/batch", files={"file": ("b.csv", "x\n1")}).status_code == 422
