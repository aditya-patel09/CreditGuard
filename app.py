"""Streamlit dashboard (client of the API). Run: streamlit run app.py"""
import os
import httpx, matplotlib.pyplot as plt, pandas as pd, streamlit as st

API = os.getenv("API_URL", "http://127.0.0.1:8000")
st.set_page_config(page_title="CreditGuard", layout="wide")
st.title("CreditGuard")
st.caption("Default-risk estimates to support a human reviewer. It does not approve or reject loans.")

def call(method, path, **kw):
    try:
        r = httpx.request(method, API + path, timeout=60, **kw)
        r.raise_for_status()
        return r.json()
    except httpx.HTTPStatusError as e:
        st.error(f"Request rejected: {e.response.json().get('detail')}")
    except httpx.HTTPError:
        st.error(f"Cannot reach the API at {API}. Start it with: uvicorn api:app")
    st.stop()

one, many, compare = st.tabs(["Single applicant", "Batch CSV", "Model comparison"])
with one:
    with st.form("applicant"):
        cols, data = st.columns(3), {}
        fields = [("LOAN", "Loan amount", 15000.0), ("MORTDUE", "Mortgage balance", 65000.0),
                  ("VALUE", "Property value", 90000.0), ("YOJ", "Years in job", 7.0),
                  ("DEROG", "Derogatory reports", 0.0), ("DELINQ", "Delinquent credit lines", 0.0),
                  ("CLAGE", "Oldest credit line (months)", 170.0), ("NINQ", "Recent inquiries", 1.0),
                  ("CLNO", "Credit lines", 20.0), ("DEBTINC", "Debt-to-income (%)", 35.0)]
        for i, (key, label, default) in enumerate(fields):
            data[key] = cols[i % 3].number_input(label + " (clear if unknown)" if key != "LOAN" else label,
                                                 min_value=0.0, value=default)
        data["REASON"] = cols[1].selectbox("Reason", ["DebtCon", "HomeImp", None])
        data["JOB"] = cols[2].selectbox("Job", ["Other", "ProfExe", "Office", "Mgr", "Self", "Sales", None])
        go = st.form_submit_button("Estimate risk")
    if go:
        r = call("POST", "/predict", json=data)
        st.metric("Estimated default risk", f"{r['default_risk']:.1%}")
        msg = f"Review threshold: {r['threshold']:.1%}. "
        if r["needs_review"]:
            st.warning(msg + "Flagged for closer human review.")
        else:
            st.info(msg + "Below the threshold. Standard checks still apply.")
        e = pd.DataFrame(r["explanation"]).iloc[::-1]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh(e.feature, e.contribution, color=["#b23a48" if v > 0 else "#2a6f77" for v in e.contribution])
        ax.set_xlabel("SHAP contribution (right raises risk, left lowers it)")
        st.pyplot(fig)
        st.caption("Contributions describe the model's behaviour, not causes of default.")
with many:
    f = st.file_uploader("CSV with the 12 applicant columns (try data/sample_batch.csv)", type="csv")
    if f:
        out = pd.DataFrame(call("POST", "/predict/batch", files={"file": (f.name, f.getvalue())})["rows"])
        st.dataframe(out.sort_values("default_risk", ascending=False))
        st.download_button("Download results", out.to_csv(index=False), "creditguard_results.csv")
        pick = st.number_input("Explain row number", 0, len(out) - 1, 0)
        row = {k: (None if pd.isna(v) else v) for k, v in out.iloc[pick].items()
               if k in ["LOAN", "MORTDUE", "VALUE", "REASON", "JOB", "YOJ", "DEROG", "DELINQ",
                        "CLAGE", "NINQ", "CLNO", "DEBTINC"]}
        st.bar_chart(pd.DataFrame(call("POST", "/predict", json=row)["explanation"]).set_index("feature"),
                     horizontal=True)
with compare:
    m = call("GET", "/metrics")
    table = pd.DataFrame(m["results"]).set_index("model")
    st.write(f"Selected by cross-validated ROC-AUC: **{m['chosen']}**. Test set: {m['test_rows']} rows.")
    st.dataframe(table.drop(columns="confusion").style.format("{:.3f}"))
    st.bar_chart(table[["roc_auc", "f1", "recall", "precision"]], stack=False)
    for col, name in zip(st.columns(3) * 2, table.index):
        col.image(f"reports/cm_{name.lower().replace(' ', '_')}.png")
    if os.path.exists("reports/shap_summary.png"):
        st.image("reports/shap_summary.png", caption="Global SHAP summary")
