import os
import sys
import tempfile
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from frontend_api import run_analysis

st.set_page_config(
    page_title="Predictive AI Studio",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background: linear-gradient(135deg, #07111f 0%, #0f172a 100%); color: white; }
    .block-container { padding-top: 2rem; }
    .hero { background: rgba(15, 23, 42, 0.75); border: 1px solid #334155; border-radius: 18px; padding: 1.4rem 1.4rem 1.2rem; margin-bottom: 1rem; }
    .hero h1 { color: #8b5cf6; margin-bottom: 0.4rem; }
    .hero p { color: #cbd5e1; }
    .card { background: rgba(15, 23, 42, 0.8); border: 1px solid #334155; border-radius: 14px; padding: 1rem; margin-bottom: 1rem; }
    .chip { display: inline-block; padding: 0.3rem 0.7rem; border-radius: 999px; background: #1d4ed8; color: white; margin: 0.2rem 0.3rem 0.2rem 0; font-size: 0.85rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

st.sidebar.title("Predictive AI")
st.sidebar.caption("A Julius-style workspace for dataset analysis")

with st.sidebar:
    st.markdown("### Quick prompts")
    sample_prompts = [
        "Predict customer churn using the available features",
        "Find the best target column for this dataset and analyze it",
        "Build a classification model for this data",
        "Forecast trends from the time-based columns",
    ]
    for prompt in sample_prompts:
        if st.button(prompt, use_container_width=True):
            st.session_state.query = prompt

    st.markdown("### How it works")
    st.info("Upload a CSV file, describe the task in plain English, and the app will run the backend pipeline and show the results.")

st.markdown(
    """
    <div class="hero">
        <h1>Predictive AI Studio</h1>
        <p>Upload your dataset, ask for an analysis in natural language, and receive an end-to-end predictive workflow with model insights.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

col1, col2 = st.columns([1.1, 0.9])
with col1:
    uploaded_file = st.file_uploader("Upload a CSV dataset", type=["csv"], help="Use a local CSV file for training and analysis")
    query = st.text_area(
        "What would you like to do?",
        value=st.session_state.get("query", "Predict customer churn from the data"),
        height=120,
        placeholder="Example: Predict customer churn from the available features",
    )
    st.session_state.query = query

with col2:
    st.markdown("<div class='card'><h3>Suggested workflow</h3></div>", unsafe_allow_html=True)
    st.markdown("<span class='chip'>Upload data</span><span class='chip'>Describe task</span><span class='chip'>Run backend</span><span class='chip'>Review insights</span>", unsafe_allow_html=True)
    st.markdown("<div class='card'><h4>Backend status</h4><p>The app connects to the analysis pipeline in the repository and returns its output directly in the browser.</p></div>", unsafe_allow_html=True)

run_clicked = st.button("Run analysis", type="primary", use_container_width=True)

if run_clicked:
    if uploaded_file is None:
        st.error("Please upload a CSV file before running the analysis.")
        st.stop()

    if not query.strip():
        st.error("Please describe the task you want the backend to perform.")
        st.stop()

    with st.spinner("Running the predictive analysis pipeline..."):
        temp_file = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
        temp_file.write(uploaded_file.getvalue())
        temp_file.close()
        temp_path = temp_file.name

        try:
            result = run_analysis(query, temp_path)
            df = pd.read_csv(temp_path)
        except Exception as exc:
            err_msg = str(exc)
            if any(term in err_msg.lower() for term in ["quota", "rate-limit", "too many requests", "429"]):
                st.error(
                    "Gemini quota exceeded or rate limit reached. Please wait a few moments and try again."
                )
            else:
                st.error(f"Analysis failed: {err_msg}")
            if os.path.exists(temp_path):
                os.unlink(temp_path)
            st.stop()
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

    st.success("Analysis completed")

    st.markdown("<div class='card'><h3>Results</h3></div>", unsafe_allow_html=True)
    st.write(f"**Query:** {result.get('query', query)}")
    st.write(f"**Detected task:** {result.get('detected_task', 'n/a')}")
    st.write(f"**Detected target:** {result.get('detected_target', 'n/a')}")

    st.subheader("Dataset preview")
    st.dataframe(df.head(), use_container_width=True)

    st.subheader("Pipeline output")
    st.json(result.get("pipeline_result", {}))

    if result.get("sandbox"):
        st.subheader("Sandbox output")
        st.json(result["sandbox"])

else:
    st.info("Upload a dataset and click Run analysis to begin.")
