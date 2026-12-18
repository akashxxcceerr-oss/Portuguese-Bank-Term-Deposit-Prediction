import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import xgboost as xgb


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="Portuguese Bank Term Deposit Prediction",
    page_icon="🏦",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_FILE = BASE_DIR / "models" / "xgb_model.json"
CONFIG_FILE = BASE_DIR / "models" / "model_config.json"


# --------------------------------------------------
# UI/UX STYLING
# --------------------------------------------------
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1120px;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0F2942 0%, #1E4E79 60%, #0D9488 100%);
        padding: 1.5rem 2rem;
        border-radius: 14px;
        color: #FFFFFF;
        margin-bottom: 1.5rem;
        box-shadow: 0 6px 20px rgba(15, 41, 66, 0.15);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.28);
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 0.55rem;
        color: #F8FAFC;
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 700;
        color: #FFFFFF;
    }
    .hero-banner p {
        margin: 0.35rem 0 0 0;
        font-size: 0.95rem;
        color: #E2E8F0;
    }
    div[data-testid="stMetric"] {
        background-color: rgba(248, 250, 252, 0.06);
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-left: 4px solid #0D9488;
        padding: 0.9rem 1.1rem;
        border-radius: 10px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# MODEL LOADER & PRE-CALL SCORING (NO JOBLIB)
# --------------------------------------------------
@st.cache_resource
def load_model_assets():
    """Load the native JSON XGBoost booster and preprocessing config."""
    if not MODEL_FILE.exists() or not CONFIG_FILE.exists():
        raise FileNotFoundError(
            "Model files missing in 'models/' (xgb_model.json and model_config.json)."
        )

    with open(CONFIG_FILE, "r", encoding="utf-8") as file:
        config = json.load(file)

    booster = xgb.Booster()
    booster.load_model(str(MODEL_FILE))
    return booster, config


def predict_subscription_probability(customer_data: dict, booster: xgb.Booster, config: dict) -> float:
    """Standardize numeric features, one-hot encode categoricals, and return calibrated probability."""
    num_vals = [
        (float(customer_data[col]) - mean) / scale
        for col, mean, scale in zip(config["num_cols"], config["num_mean"], config["num_scale"])
    ]

    cat_vals = []
    for col in config["cat_cols"]:
        value = customer_data[col]
        for category in config["cat_categories"][col]:
            cat_vals.append(1.0 if value == category else 0.0)

    feature_matrix = np.array([num_vals + cat_vals], dtype=np.float32)
    raw_prob = float(booster.predict(xgb.DMatrix(feature_matrix))[0])

    # Apply Platt sigmoid calibration
    eps = 1e-15
    clipped = min(max(raw_prob, eps), 1.0 - eps)
    logit = math.log(clipped / (1.0 - clipped))
    z = config["platt_coef"] * logit + config["platt_intercept"]
    return float(1.0 / (1.0 + math.exp(-z)))


# --------------------------------------------------
# HEADER
# --------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <h1>🏦 Portuguese Bank Term Deposit Prediction</h1>
        <p>Enter customer and campaign details available before dialing to estimate subscription likelihood.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

try:
    booster, config = load_model_assets()
except Exception as error:
    st.error(f"Model could not be loaded: {error}")
    st.stop()


# --------------------------------------------------
# CUSTOMER INPUT FORM
# --------------------------------------------------
st.subheader("Customer Information")

with st.form("customer_form"):
    st.markdown("#### 1. Personal Details")
    col1, col2, col3 = st.columns(3)

    with col1:
        age = st.number_input("Age", min_value=18, max_value=100, value=40)
        job = st.selectbox(
            "Job",
            [
                "admin.", "blue-collar", "entrepreneur", "housemaid",
                "management", "retired", "self-employed", "services",
                "student", "technician", "unemployed", "unknown",
            ],
        )

    with col2:
        marital = st.selectbox(
            "Marital Status",
            ["married", "single", "divorced", "unknown"],
        )
        education = st.selectbox(
            "Education",
            [
                "university.degree", "high.school", "professional.course",
                "basic.9y", "basic.6y", "basic.4y", "illiterate", "unknown",
            ],
        )

    with col3:
        default = st.selectbox("Credit in Default", ["no", "unknown", "yes"])
        housing = st.selectbox("Housing Loan", ["yes", "no", "unknown"])
        loan = st.selectbox("Personal Loan", ["no", "yes", "unknown"])

    st.divider()
    st.markdown("#### 2. Current Campaign & Contact Details")
    col4, col5, col6 = st.columns(3)

    with col4:
        contact = st.selectbox("Contact Method", ["cellular", "telephone"])
        campaign = st.number_input(
            "Contacts in Current Campaign",
            min_value=1,
            max_value=56,
            value=1,
            help="Values above 10 are capped to match training preprocessing.",
        )

    with col5:
        month = st.selectbox(
            "Contact Month",
            ["mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"],
            index=2,
        )
        day_of_week = st.selectbox(
            "Day of Week",
            ["mon", "tue", "wed", "thu", "fri"],
        )

    with col6:
        threshold = st.slider(
            "Decision Threshold",
            min_value=0.05,
            max_value=0.95,
            value=float(config.get("default_threshold", 0.35)),
            step=0.01,
            help="Lower thresholds capture more subscribers; higher thresholds reduce unnecessary calls.",
        )

    st.divider()
    st.markdown("#### 3. Previous Campaign History")
    col7, col8, col9 = st.columns(3)

    with col7:
        prev_status = st.selectbox(
            "Was the Customer Contacted Before?",
            ["No", "Yes"],
        )
        days_since_last = st.number_input(
            "Days Since Last Contact (if Yes)",
            min_value=0,
            max_value=998,
            value=6,
            help="Used only when 'Was the Customer Contacted Before?' is set to Yes.",
        )

    with col8:
        previous = st.number_input(
            "Previous Campaign Contacts",
            min_value=0,
            max_value=7,
            value=0,
        )

    with col9:
        poutcome = st.selectbox(
            "Previous Campaign Outcome",
            ["nonexistent", "failure", "success"],
        )

    submitted = st.form_submit_button(
        "Predict Customer Subscription",
        type="primary",
        width="stretch",
    )


# --------------------------------------------------
# PREDICTION RESULT
# --------------------------------------------------
if submitted:
    if prev_status == "No":
        never_contacted = 1
        pdays_val = 0
        previous_val = 0
        poutcome_val = "nonexistent"
    else:
        never_contacted = 0
        pdays_val = int(days_since_last)
        previous_val = max(1, int(previous)) if int(previous) == 0 else int(previous)
        poutcome_val = poutcome

    customer_data = {
        "age": int(age),
        "campaign": min(int(campaign), 10),
        "pdays": pdays_val,
        "previous": previous_val,
        "never_contacted": never_contacted,
        "job": job,
        "marital": marital,
        "education": education,
        "default": default,
        "housing": housing,
        "loan": loan,
        "contact": contact,
        "month": month,
        "day_of_week": day_of_week,
        "poutcome": poutcome_val,
    }

    customer_df = pd.DataFrame([customer_data], columns=config["feature_columns"])

    try:
        probability = predict_subscription_probability(customer_data, booster, config)
        will_subscribe = probability >= threshold

        st.divider()
        st.subheader("Prediction Result")

        m1, m2, m3 = st.columns(3)
        m1.metric("Subscription Probability", f"{probability:.2%}")
        m2.metric("Decision Threshold", f"{threshold:.0%}")
        m3.metric(
            "Recommended Action",
            "CALL — High Priority" if will_subscribe else "SKIP — Low Priority",
        )

        st.progress(min(max(probability, 0.0), 1.0))

        if will_subscribe:
            st.success(
                f"Customer probability ({probability:.2%}) meets or exceeds the {threshold:.0%} threshold. "
                "Prioritize this customer for outbound contact."
            )
        else:
            st.info(
                f"Customer probability ({probability:.2%}) is below the {threshold:.0%} threshold. "
                "Assign lower priority when agent capacity is limited."
            )

        with st.expander("View Processed Customer Features"):
            st.dataframe(customer_df, width="stretch", hide_index=True)

    except Exception as error:
        st.error(f"Prediction failed: {error}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.divider()
st.caption(
    f"Portuguese Bank Term Deposit Prediction | Model: {config.get('model_name', 'Calibrated XGBoost')}"
)
