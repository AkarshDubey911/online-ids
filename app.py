"""Streamlit dashboard for the online IDS educational demo."""
from pathlib import Path
import streamlit as st
import plotly.express as px
from ids.data import demo_stream, load_csvs
from ids.stream import run_stream
from ids.evaluation import batch_random_forest

st.set_page_config(page_title="Online IDS", page_icon="🛡️", layout="wide")
st.title("🛡️ Online Intrusion Detection System")
st.caption("Each record is scored first, then used for learning. Demo output is simulated and is not a network sensor.")
with st.sidebar:
    st.header("Stream settings")
    mode = st.radio("Traffic source", ["Generated demo", "CIC-IDS2017 CSV files"])
    rows = st.slider("Records to process", 100, 5000, 1200, 100)
    weight = st.slider("Attack learning weight", 1.0, 10.0, 3.0, .5)
    if mode == "CIC-IDS2017 CSV files":
        files = st.file_uploader("Upload CSV file(s)", type="csv", accept_multiple_files=True)
        run = st.button("Process stream", type="primary", disabled=not files)
    else:
        files = []
        run = st.button("Run demo stream", type="primary")
if run:
    with st.spinner("Scoring and learning from records in order…"):
        if files:
            import pandas as pd
            data = pd.concat([pd.read_csv(f, low_memory=False) for f in files], ignore_index=True)
            data.columns = [c.strip() for c in data.columns]
            label_col = next((c for c in ("Label", "label", "class", "Class") if c in data), None)
            if not label_col:
                st.error("CSV must contain a CIC-IDS2017 Label column.")
                st.stop()
            if label_col != "Label": data = data.rename(columns={label_col: "Label"})
            if "Timestamp" in data:
                data["Timestamp"] = pd.to_datetime(data["Timestamp"], errors="coerce", dayfirst=True)
                data = data.sort_values("Timestamp", kind="stable", na_position="last")
            data = data.iloc[:rows].reset_index(drop=True)
        else:
            data = demo_stream(rows)
        metrics_df, traffic, events, counts = run_stream(data, max_rows=rows, class_weight=weight)
        batch_result = batch_random_forest(data)
        st.session_state.update(metrics_df=metrics_df, traffic=traffic, events=events, counts=counts, batch_result=batch_result)
if "metrics_df" in st.session_state:
    m = st.session_state.metrics_df
    latest = m.sort_values("record").groupby("model", as_index=False).tail(1)
    cols = st.columns(4)
    cols[0].metric("Records", int(latest.record.max()))
    cols[1].metric("Attack records", st.session_state.counts["attack"])
    cols[2].metric("Drift events", len(st.session_state.events))
    cols[3].metric("Latest F1 (best)", f"{latest.f1.max():.3f}")
    st.subheader("Prequential performance over time")
    metric = st.selectbox("Metric", ["f1", "accuracy", "recall", "precision", "roc_auc", "fpr", "window_error"])
    st.plotly_chart(px.line(m, x="record", y=metric, color="model", title=f"{metric.replace('_',' ').title()}"), use_container_width=True)
    st.subheader("Current model results")
    st.dataframe(latest[["model", "accuracy", "precision", "recall", "f1", "roc_auc", "fpr", "latency_ms"]].style.format({c:"{:.3f}" for c in ["accuracy","precision","recall","f1","roc_auc","fpr","latency_ms"]}), use_container_width=True)
    if st.session_state.batch_result:
        st.subheader("Fixed batch Random Forest reference")
        st.caption("Trained once on the first 70% of the chronological rows, then evaluated on the final 30%; it does not update after drift.")
        st.dataframe([st.session_state.batch_result], use_container_width=True)
    st.subheader("Recent traffic predictions")
    st.dataframe(st.session_state.traffic.tail(30), use_container_width=True)
    st.subheader("Drift events")
    if st.session_state.events.empty: st.info("No ADWIN drift event was recorded in this run.")
    else: st.dataframe(st.session_state.events, use_container_width=True)
else:
    st.info("Choose a source and start a stream. The generated demo introduces a new attack family partway through.")
