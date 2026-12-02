
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
import pandas as pd

from src.predictive_maintenance.inference import predict_rul


st.set_page_config(
    page_title="Aircraft Engine Predictive Maintenance",
    page_icon="⚙️",
    layout="wide",
)

st.title("Aircraft Engine Predictive Maintenance")
st.caption("Remaining Useful Life prediction using XGBoost")

uploaded_file = st.file_uploader(
    "Upload engine sensor data (CSV)",
    type=["csv"],
)

if uploaded_file is not None:
    try:
        data = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Data")
        st.write(f"Rows: {len(data):,} | Columns: {len(data.columns)}")
        st.dataframe(data.head(), use_container_width=True)

        if st.button("Predict Remaining Useful Life", type="primary"):
            with st.spinner("Generating predictions..."):
                predictions = predict_rul(data)

            predictions["Maintenance_Status"] = predictions[
                "predicted_RUL"
            ].apply(
                lambda rul: (
                    "Critical" if rul <= 20
                    else "Warning" if rul <= 50
                    else "Healthy"
                )
            )

            st.subheader("Prediction Results")

            critical = (predictions["predicted_RUL"] <= 20).sum()
            warning = (
                (predictions["predicted_RUL"] > 20)
                & (predictions["predicted_RUL"] <= 50)
            ).sum()
            healthy = (predictions["predicted_RUL"] > 50).sum()

            col1, col2, col3, col4 = st.columns(4)

            col1.metric("Engines", len(predictions))
            col2.metric("Critical", int(critical))
            col3.metric("Warning", int(warning))
            col4.metric("Healthy", int(healthy))

            st.subheader("Engine RUL Predictions")

            status_filter = st.multiselect(
                "Filter by maintenance status",
                ["Critical", "Warning", "Healthy"],
                default=["Critical", "Warning", "Healthy"],
            )

            filtered = predictions[
                predictions["Maintenance_Status"].isin(status_filter)
            ]

            st.dataframe(
                filtered,
                use_container_width=True,
                hide_index=True,
            )

            csv = predictions.to_csv(index=False).encode("utf-8")

            st.download_button(
                "Download Predictions CSV",
                data=csv,
                file_name="engine_rul_predictions.csv",
                mime="text/csv",
            )

    except Exception as error:
        st.error(f"Prediction failed: {error}")

else:
    st.info("Upload a CSV containing engine sensor readings to begin.")
