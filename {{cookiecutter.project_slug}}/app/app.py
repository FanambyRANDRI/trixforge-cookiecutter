import numpy as np
import streamlit as st

st.set_page_config(page_title="{{cookiecutter.project_name}}", layout="wide")
st.title("{{cookiecutter.project_name}}")
st.caption("Author: {{cookiecutter.author_name}}")

st.markdown("---")

st.header("Run Inference")
st.info("Upload a CSV file to generate predictions.")

uploaded_file = st.file_uploader("Upload CSV", type=["csv"])

if uploaded_file is not None:
    import pandas as pd
    df = pd.read_csv(uploaded_file)
    st.subheader("Preview")
    st.dataframe(df.head())

    if st.button("Predict"):
        try:
            from src.pipelines.inference_pipeline import run_inference_pipeline
            predictions = run_inference_pipeline(df)
            df["prediction"] = predictions
            st.subheader("Results")
            st.dataframe(df)
            st.download_button(
                "Download predictions",
                df.to_csv(index=False),
                "predictions.csv",
                "text/csv",
            )
        except Exception as e:
            st.error(f"Prediction failed: {e}")
