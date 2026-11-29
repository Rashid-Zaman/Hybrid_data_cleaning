import streamlit as st
import pandas as pd
import tempfile
import os
import sys
import plotly.express as px

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from main import run_hybrid_pipeline

st.set_page_config(page_title="Hybrid Data Cleaning System (30K-Optimized)", layout="wide")
st.title("Hybrid Data Cleaning System (Rule-Based + Batched/Cached LLM)")
st.caption("Optimized for 30,000+ records with vectorized rules, deduplication caching, batch inference, and checkpointing.")

st.sidebar.header("Configuration")
mode = st.sidebar.selectbox("Pipeline Mode", ["hybrid", "rule_only", "llm_only"])
batch_size = st.sidebar.slider("LLM Batch Size", min_value=1, max_value=50, value=20)
mock_llm = st.sidebar.checkbox("Offline Mock LLM Mode (No Ollama needed)", value=False)

dirty_file = st.sidebar.file_uploader("1. Upload Corrupted CSV", type=["csv"])
truth_file = st.sidebar.file_uploader("2. Upload Ground Truth CSV (Optional)", type=["csv"])

if dirty_file is not None:
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = os.path.join(tmpdir, "dirty.csv")
        out_path = os.path.join(tmpdir, "cleaned.csv")
        with open(in_path, "wb") as f:
            f.write(dirty_file.getbuffer())

        truth_path = None
        if truth_file is not None:
            truth_path = os.path.join(tmpdir, "truth.csv")
            with open(truth_path, "wb") as f:
                f.write(truth_file.getbuffer())

        if st.button("Run Optimized Cleaning Pipeline", type="primary"):
            with st.spinner("Executing pipeline..."):
                res = run_hybrid_pipeline(
                    input_path=in_path,
                    output_path=out_path,
                    truth_path=truth_path,
                    mode=mode,
                    batch_size=batch_size,
                    mock_llm=mock_llm,
                    run_id="streamlit_run",
                    clear_checkpoint=True,
                )
            st.success("Cleaning Complete!")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Rows Processed", res["performance"]["rows"])
            c2.metric("Total Time (s)", res["performance"]["total_time_sec"])
            c3.metric("LLM Requests Made", res["performance"]["llm_requests_made"])
            c4.metric("Cache Hit Rate", f"{res['performance']['cache_hit_rate']*100:.1f}%")

            cleaned_df = pd.read_csv(out_path)
            st.dataframe(cleaned_df.head(20))
            st.download_button("Download Cleaned CSV", cleaned_df.to_csv(index=False).encode("utf-8"), "dataset_cleaned.csv", "text/csv")

            if res["metrics"]:
                st.subheader("Evaluation Metrics")
                st.json(res["metrics"])
