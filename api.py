"""FastAPI backend. Run: uvicorn api:app --port 8000"""
import io, json
import pandas as pd
from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel, ConfigDict, Field
from creditguard.core import load, predict, explain

NOTE = "Statistical risk estimate for human review. Not a lending decision."
app = FastAPI(title="CreditGuard", description=NOTE)
bundle = load()

class Applicant(BaseModel):
    model_config = ConfigDict(extra="forbid")
    LOAN: float = Field(gt=0)
    MORTDUE: float | None = Field(None, ge=0)
    VALUE: float | None = Field(None, gt=0)
    REASON: str | None = None
    JOB: str | None = None
    YOJ: float | None = Field(None, ge=0)
    DEROG: float | None = Field(None, ge=0)
    DELINQ: float | None = Field(None, ge=0)
    CLAGE: float | None = Field(None, ge=0)
    NINQ: float | None = Field(None, ge=0)
    CLNO: float | None = Field(None, ge=0)
    DEBTINC: float | None = Field(None, ge=0)

@app.get("/health")
def health():
    return {"status": "ok", "model": bundle["name"], "threshold": bundle["threshold"]}

@app.get("/metrics")
def metrics():
    with open("reports/metrics.json") as f:
        return json.load(f)

@app.post("/predict")
def single(a: Applicant):
    df = pd.DataFrame([a.model_dump()])
    row = predict(bundle, df).iloc[0]
    return {"default_risk": float(row.default_risk), "needs_review": bool(row.needs_review),
            "threshold": bundle["threshold"], "explanation": explain(bundle, df), "note": NOTE}

@app.post("/predict/batch")
def batch(file: UploadFile):
    raw = file.file.read(2_000_001)
    if len(raw) > 2_000_000:
        raise HTTPException(413, "File exceeds 2 MB")
    try:
        df = pd.read_csv(io.BytesIO(raw))
        if df.empty:
            raise ValueError("No rows")
        out = pd.concat([df, predict(bundle, df)], axis=1)
    except (ValueError, pd.errors.ParserError) as e:
        raise HTTPException(422, str(e))
    return {"rows": json.loads(out.to_json(orient="records")), "note": NOTE}
