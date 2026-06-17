"""
Borouge ML Internship 2026 — Live Prediction Tool
====================================================
Takes Factor inputs from the user and predicts all 10 Response variables
using the baseline Ridge regression models trained in Task 3.

Run locally with:   streamlit run app.py
Deploy free at:      https://share.streamlit.io
"""

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import warnings

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

# ──────────────────────────────────────────────────────────────────────────
# Page configuration — must be the first Streamlit command
# ──────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Borouge Response Predictor",
    page_icon="🧪",
    layout="centered",
)

OUTPUTS_DIR = "outputs"
VERSION = "v1.0"


# ──────────────────────────────────────────────────────────────────────────
# Cached loaders — these only run ONCE, not on every click.
# st.cache_resource is for objects like models / pipelines that shouldn't
# be re-created every time the script reruns (which happens on every
# button click or slider move in Streamlit).
# ──────────────────────────────────────────────────────────────────────────
@st.cache_resource
def load_artefacts():
    """Load the trained models, scaler, and metadata saved from the notebook."""
    scaler = joblib.load(os.path.join(OUTPUTS_DIR, f"scaler_pipeline_{VERSION}.pkl"))
    models = joblib.load(os.path.join(OUTPUTS_DIR, f"baseline_models_{VERSION}.pkl"))
    factor_ranges = joblib.load(os.path.join(OUTPUTS_DIR, f"factor_ranges_{VERSION}.pkl"))
    columns = joblib.load(os.path.join(OUTPUTS_DIR, f"column_names_{VERSION}.pkl"))
    return scaler, models, factor_ranges, columns


@st.cache_data
def load_real_samples():
    """Load the original 7 real lab samples (used for the 'load example' button)."""
    return pd.read_csv(os.path.join(OUTPUTS_DIR, f"real_samples_{VERSION}.csv"))


# Approximate R² per response from Task 3 test-set evaluation.
# Shown to the user so they know how much to trust each prediction.
RESPONSE_R2 = {
    "Response_1": 0.981, "Response_2": 0.641, "Response_3": 0.986,
    "Response_4": 0.942, "Response_5": 0.781, "Response_6": 0.814,
    "Response_7": 0.795, "Response_8": 0.926, "Response_9": 0.125,
    "Response_10": 0.909,
}


def confidence_label(r2: float) -> tuple[str, str]:
    """Map an R² score to a human-readable confidence label and colour."""
    if r2 >= 0.90:
        return "High confidence", "🟢"
    elif r2 >= 0.70:
        return "Moderate confidence", "🟡"
    else:
        return "Low confidence", "🔴"


# ──────────────────────────────────────────────────────────────────────────
# Load everything once
# ──────────────────────────────────────────────────────────────────────────
try:
    scaler, models, factor_ranges, columns = load_artefacts()
    real_samples = load_real_samples()
    factor_cols = columns["factor_cols"]
    response_cols = columns["response_cols"]
except FileNotFoundError as e:
    st.error(
        f"Could not find model files in `{OUTPUTS_DIR}/`. "
        f"Make sure the `outputs/` folder (with the .pkl files from the "
        f"notebook) is uploaded alongside this app.\n\nDetails: {e}"
    )
    st.stop()


# ──────────────────────────────────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────────────────────────────────
st.title("🧪 Borouge Response Predictor")
st.markdown(
    "Enter process **Factor** values below to predict all 10 **Response** "
    "variables, using the baseline Ridge regression models from Task 3."
)

with st.expander("ℹ️  About this tool", expanded=False):
    st.markdown(
        """
This tool is a **surrogate model** — a fast computational stand-in for a
physical lab experiment. It was trained on:

- **7 real experimental samples** (the original Masked_Data.xlsx)
- Augmented to **50 samples** using **kNN interpolation** (Task 2)
- Modelled with **Ridge Regression** (Task 3 baseline)

**Important caveat:** with only 7 real samples, predictions are most
reliable when inputs are close to the real data's operating range
(shown next to each slider). Extrapolating far outside this range is
not recommended — the model has never seen that region of the process
space.
"""
    )

st.divider()


# ──────────────────────────────────────────────────────────────────────────
# Input section
# ──────────────────────────────────────────────────────────────────────────
st.subheader("1️⃣  Enter Factor Values")

# "Load example" button — fills in a real sample so users can see expected output
col_a, col_b = st.columns([3, 1])
with col_a:
    st.caption(
        "Adjust the sliders, or load a real lab sample to see how close "
        "the model gets to the actual measured outcome."
    )
with col_b:
    example_choice = st.selectbox(
        "Load example",
        options=["—"] + real_samples["Sample ID"].tolist(),
        label_visibility="collapsed",
    )

# Determine default slider values: either a loaded example or the dataset mean
if example_choice != "—":
    example_row = real_samples[real_samples["Sample ID"] == example_choice].iloc[0]
    defaults = {f: float(example_row[f]) for f in factor_cols}
else:
    defaults = {f: factor_ranges[f]["mean"] for f in factor_cols}

# Build one slider per active factor, bounded by the real data range
# (with a small margin so users can explore slightly beyond it if they choose)
user_inputs = {}
for f in factor_cols:
    r = factor_ranges[f]
    margin = (r["max"] - r["min"]) * 0.25 if r["max"] > r["min"] else 1.0
    user_inputs[f] = st.slider(
        label=f"{f}",
        min_value=round(r["min"] - margin, 3),
        max_value=round(r["max"] + margin, 3),
        value=round(defaults[f], 3),
        step=round((r["max"] - r["min"]) / 100, 4) if r["max"] > r["min"] else 0.01,
        help=f"Real data range: [{r['min']:.3f}, {r['max']:.3f}]  (mean: {r['mean']:.3f})",
    )
    # Warn if outside the real range
    if user_inputs[f] < r["min"] or user_inputs[f] > r["max"]:
        st.caption(f"⚠️ {f} is outside the real data range — prediction is an extrapolation.")

st.divider()


# ──────────────────────────────────────────────────────────────────────────
# Prediction section
# ──────────────────────────────────────────────────────────────────────────
st.subheader("2️⃣  Predicted Responses")

predict_clicked = st.button("🔮 Predict", type="primary", use_container_width=True)

if predict_clicked:
    # Build a single-row DataFrame in the exact column order the scaler expects
    input_df = pd.DataFrame([user_inputs])[factor_cols]

    # Apply the SAME scaler fitted in Task 2 — never fit a new one here
    input_scaled = scaler.transform(input_df)

    # Predict every response using its own trained model
    predictions = {}
    for resp in response_cols:
        predictions[resp] = float(models[resp].predict(input_scaled)[0])

    # Display as a clean table with confidence indicators
    rows = []
    for resp in response_cols:
        r2 = RESPONSE_R2.get(resp, None)
        label, emoji = confidence_label(r2) if r2 is not None else ("Unknown", "⚪")
        rows.append({
            "Response": resp,
            "Predicted Value": round(predictions[resp], 4),
            "Model R² (test set)": r2,
            "Confidence": f"{emoji} {label}",
        })

    result_df = pd.DataFrame(rows)
    st.dataframe(
        result_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Model R² (test set)": st.column_config.ProgressColumn(
                "Model R² (test set)", min_value=0, max_value=1, format="%.3f"
            ),
        },
    )

    st.caption(
        "🟢 High confidence (R²≥0.90)   🟡 Moderate (R²≥0.70)   🔴 Low (R²<0.70) — "
        "treat low-confidence predictions as indicative only."
    )

    # If the user loaded a real example, show actual-vs-predicted comparison
    if example_choice != "—":
        st.divider()
        st.subheader("📊 Comparison with Actual Lab Result")
        compare_rows = []
        for resp in response_cols:
            actual = float(example_row[resp])
            pred = predictions[resp]
            compare_rows.append({
                "Response": resp,
                "Actual (lab)": round(actual, 4),
                "Predicted": round(pred, 4),
                "Abs. Error": round(abs(actual - pred), 4),
            })
        compare_df = pd.DataFrame(compare_rows)
        st.dataframe(compare_df, use_container_width=True, hide_index=True)
else:
    st.info("👆 Set your Factor values above, then click **Predict**.")


# ──────────────────────────────────────────────────────────────────────────
# Footer
# ──────────────────────────────────────────────────────────────────────────
st.divider()
st.caption(
    "Borouge ML Internship 2026 · Baseline model: Ridge Regression (Task 3) · "
    "Training data: kNN-augmented (7 real + 43 synthetic samples, Task 2)"
)
