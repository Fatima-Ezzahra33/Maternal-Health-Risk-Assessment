import streamlit as st
import numpy as np
import joblib
import pandas as pd

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Maternal Health Risk",
    page_icon=None,
    layout="centered",
)

# ── Minimal custom CSS ─────────────────────────────────────────────────────────
st.markdown("""
<style>
    /* Hide Streamlit branding */
    #MainMenu, footer, header {visibility: hidden;}

    /* Typography */
    html, body, [class*="css"] {
        font-family: 'Inter', 'Helvetica Neue', Arial, sans-serif;
    }

    /* Card-style result block */
    .result-card {
        padding: 1.5rem 2rem;
        border-radius: 4px;
        margin-top: 1.5rem;
        font-size: 1.1rem;
        font-weight: 500;
        letter-spacing: 0.02em;
    }
    .low  { background: #f0faf4; border-left: 4px solid #2d7a4f; color: #1a4731; }
    .mid  { background: #fffbf0; border-left: 4px solid #c8870a; color: #6b4400; }
    .high { background: #fff4f4; border-left: 4px solid #c0392b; color: #6b1a1a; }

    /* Subtext */
    .subtext { font-size: 0.85rem; color: #888; margin-top: 0.4rem; }

    /* Divider spacing */
    hr { margin: 2rem 0; border: none; border-top: 1px solid #e8e8e8; }
</style>
""", unsafe_allow_html=True)


# ── Load artifacts ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model = joblib.load("gbc_model.pkl")
    scaler = joblib.load("scaler.pkl")
    return model, scaler

try:
    model, scaler = load_artifacts()
    artifacts_loaded = True
except FileNotFoundError as e:
    artifacts_loaded = False
    missing = str(e)


# ── Header ─────────────────────────────────────────────────────────────────────
st.title("Maternal Health Risk Assessment")
st.markdown(
    "Enter patient vitals below. The model will classify maternal risk as "
    "**Low**, **Mid**, or **High** based on clinical indicators."
)
st.markdown("<hr>", unsafe_allow_html=True)

if not artifacts_loaded:
    st.error(
        f"Model artifacts could not be loaded: `{missing}`\n\n"
        "Ensure `gbc_model.pkl` and `scaler.pkl` are in the same directory as this app. "
        "See **Setup** instructions below."
    )
    with st.expander("Setup instructions"):
        st.code("""
# Add this to the end of your notebook before running the app:

import joblib
joblib.dump(gbc_model, "gbc_model.pkl")
joblib.dump(scaler,    "scaler.pkl")   # <-- the StandardScaler fitted on training data
        """, language="python")
    st.stop()


# ── Feature names (must match training column order) ──────────────────────────
FEATURE_NAMES = ["Age", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]


# ── Input form ─────────────────────────────────────────────────────────────────
with st.form("patient_form"):
    col1, col2 = st.columns(2)

    with col1:
        age = st.number_input(
            "Age (years)",
            min_value=10, max_value=70, value=25, step=1,
        )
        diastolic_bp = st.number_input(
            "Diastolic Blood Pressure (mmHg)",
            min_value=40, max_value=120, value=80, step=1,
        )
        bs = st.number_input(
            "Blood Sugar (mmol/L)",
            min_value=6.0, max_value=20.0, value=7.5, step=0.1, format="%.1f",
        )

    with col2:
        body_temp = st.number_input(
            "Body Temperature (F)",
            min_value=97.0, max_value=104.0, value=98.6, step=0.1, format="%.1f",
        )
        heart_rate = st.number_input(
            "Heart Rate (bpm)",
            min_value=40, max_value=90, value=72, step=1,
        )

    submitted = st.form_submit_button("Predict Risk Level", use_container_width=True)


# ── Prediction ─────────────────────────────────────────────────────────────────
if submitted:

    features = pd.DataFrame([{
        "Age": age,
        "DiastolicBP": diastolic_bp,
        "BS": bs,
        "BodyTemp": body_temp,
        "HeartRate": heart_rate
    }])

    # Scale and re-wrap in DataFrame to preserve feature names → suppresses sklearn warning
    features_scaled = pd.DataFrame(
        scaler.transform(features),
        columns=FEATURE_NAMES,
    )

    prediction = model.predict(features_scaled)[0]
    probabilities = model.predict_proba(features_scaled)[0]

    labels = {0: "Low Risk", 1: "Mid Risk", 2: "High Risk"}
    css_classes = {0: "low", 1: "mid", 2: "high"}
    descriptions = {
        0: "No immediate clinical concern based on the provided indicators.",
        1: "Moderate concern. Clinical monitoring is recommended.",
        2: "High concern. Immediate clinical evaluation is strongly advised.",
    }

    label = labels[prediction]
    css = css_classes[prediction]
    desc = descriptions[prediction]
    confidence = probabilities[prediction] * 100

    st.markdown(
        f"""
        <div class="result-card {css}">
            {label}
            <div class="subtext">{desc}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("<br>", unsafe_allow_html=True)

    # Probability breakdown
    st.markdown("**Prediction confidence**")
    prob_col1, prob_col2, prob_col3 = st.columns(3)
    with prob_col1:
        st.metric("Low Risk",  f"{probabilities[0]*100:.1f}%")
    with prob_col2:
        st.metric("Mid Risk",  f"{probabilities[1]*100:.1f}%")
    with prob_col3:
        st.metric("High Risk", f"{probabilities[2]*100:.1f}%")

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown(
        "<span class='subtext'>This tool is intended to assist clinical "
        "decision-making and does not replace professional medical judgment.</span>",
        unsafe_allow_html=True,
    )