import json
from pathlib import Path

import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------
st.set_page_config(
    page_title="Portuguese Bank Analytics",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
RESULTS_FILE = BASE_DIR / "results.json"
MODEL_FILE = BASE_DIR / "models" / "bank_subscription_model.joblib"

# Consistent banking color palette
NAVY = "#0F2942"
SLATE_BLUE = "#1E4E79"
TEAL = "#0D9488"
CORAL = "#E11D48"
AMBER = "#D97706"
MUTED = "#64748B"

MONTH_ORDER = ["mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


# --------------------------------------------------
# CUSTOM UI/UX STYLING
# --------------------------------------------------
st.markdown(
    """
    <style>
    /* Main container spacing */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
    }

    /* Hero banner */
    .hero-banner {
        background: linear-gradient(135deg, #0F2942 0%, #1E4E79 60%, #0D9488 100%);
        padding: 1.5rem 2rem;
        border-radius: 14px;
        color: #FFFFFF;
        margin-bottom: 1.5rem;
        box-shadow: 0 6px 20px rgba(15, 41, 66, 0.15);
    }
    .hero-banner h1 {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 700;
        color: #FFFFFF;
        letter-spacing: -0.02em;
    }
    .hero-banner p {
        margin: 0.35rem 0 0 0;
        font-size: 0.95rem;
        color: #E2E8F0;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        border: 1px solid rgba(255, 255, 255, 0.25);
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        margin-bottom: 0.6rem;
        color: #F8FAFC;
    }

    /* Styled KPI metric cards */
    div[data-testid="stMetric"] {
        background-color: rgba(248, 250, 252, 0.06);
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-left: 4px solid #0D9488;
        padding: 0.9rem 1.1rem;
        border-radius: 10px;
    }

    /* Section subheader pill */
    .section-note {
        border-left: 3px solid #1E4E79;
        padding: 0.6rem 1rem;
        background: rgba(30, 78, 121, 0.06);
        border-radius: 0 8px 8px 0;
        margin-bottom: 1rem;
        font-size: 0.92rem;
    }

    /* Recommendation card */
    .rec-card {
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-left: 4px solid #1E4E79;
        border-radius: 10px;
        padding: 0.9rem 1.1rem;
        margin-bottom: 0.75rem;
        background-color: rgba(248, 250, 252, 0.04);
    }
    .rec-card strong {
        display: block;
        margin-bottom: 0.25rem;
        font-size: 0.98rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# DATA & MODEL LOADERS
# --------------------------------------------------
@st.cache_data
def load_results():
    with open(RESULTS_FILE, "r", encoding="utf-8") as file:
        return json.load(file)


@st.cache_resource
def load_model_bundle():
    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            "Saved model not found: models/bank_subscription_model.joblib"
        )
    return joblib.load(MODEL_FILE)


def style_chart(fig, height=400, show_legend=True):
    """Apply consistent, clean typography and layout to Plotly charts."""
    fig.update_layout(
        height=height,
        margin=dict(l=20, r=20, t=55, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=13),
        title_font=dict(size=16),
        showlegend=show_legend,
        hovermode="x unified" if fig.data and fig.data[0].type == "scatter" else "closest",
    )
    fig.update_xaxes(showgrid=False, linecolor="rgba(148,163,184,0.4)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,0.2)", zerolinecolor="rgba(148,163,184,0.3)")
    return fig


if not RESULTS_FILE.exists():
    st.error("`results.json` not found. Keep it in the same folder as `app.py`.")
    st.stop()

try:
    data = load_results()
except Exception as error:
    st.error(f"Unable to load `results.json`: {error}")
    st.stop()


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------
with st.sidebar:
    st.markdown("## 🏦 Portuguese Bank")
    st.caption("Term Deposit Analytics ")
    st.divider()

    page = st.radio(
        "Dashboard Sections",
        [
            "Overview",
            "EDA Insights",
            "Model Comparison",
            "Model Evaluation",
            "Business Recommendations",
            "Challenges & Limitations",
            "Data Prediction",
        ],
    )

    st.divider()
    st.markdown("**Dataset Snapshot**")
    st.caption(
        f"• Records: **{data['n_rows_clean']:,}** (clean)\n"
        f"• Subscription Rate: **{data['overall_rate'] * 100:.2f}%**\n"
        f"• Production Model: **{data['prod_model']}**"
    )


# --------------------------------------------------
# HERO HEADER
# --------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-badge"> BANK MARKETING ANALYTICS</div>
        <h1>Portuguese Bank Term Deposit Prediction</h1>
        <p>Pre-call customer propensity modeling, campaign insights, and live scoring dashboard</p>
    </div>
    """,
    unsafe_allow_html=True,
)


# ==================================================
# 1. OVERVIEW
# ==================================================
if page == "Overview":
    st.subheader("Project Overview")
    st.markdown(
        '<div class="section-note">'
        "This dashboard summarizes exploratory insights, leak-free model benchmarks, and live "
        "pre-call propensity scoring for the Portuguese bank direct phone-call marketing dataset."
        "</div>",
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Original Records", f"{data['n_rows_raw']:,}")
    c2.metric("Clean Records", f"{data['n_rows_clean']:,}")
    c3.metric("Duplicates Removed", f"{data['dupes_dropped']:,}")
    c4.metric("Subscription Rate", f"{data['overall_rate'] * 100:.2f}%")

    st.divider()

    col_left, col_right = st.columns([1.3, 1])

    with col_left:
        yes_pct = data["overall_rate"] * 100
        no_pct = 100 - yes_pct
        target_df = pd.DataFrame(
            {"Subscription": ["Subscribed (Yes)", "Not Subscribed (No)"], "Percentage": [yes_pct, no_pct]}
        )
        fig = px.pie(
            target_df,
            names="Subscription",
            values="Percentage",
            hole=0.58,
            color="Subscription",
            color_discrete_map={"Subscribed (Yes)": TEAL, "Not Subscribed (No)": "#CBD5E1"},
            title="Target Variable Distribution",
        )
        fig.update_traces(textinfo="percent+label", textfont_size=13)
        st.plotly_chart(style_chart(fig, height=380), width="stretch")

    with col_right:
        st.subheader("Key Project Highlights")
        st.markdown(
            f"""
            - **Class Imbalance:** Only **{yes_pct:.2f}%** of contacted clients subscribed, making **PR-AUC** and **ROC-AUC** far more informative than raw accuracy.
            - **Leakage Prevention:** Post-call `duration` is excluded from production models so predictions remain valid **before dialing**.
            - **Top Champion:** **{data['prod_model']}** achieved **{data['prod_auc']:.4f} ROC-AUC** and **{data['prod_pr']:.4f} PR-AUC** on held-out test data.
            - **Targeting Impact:** Contacting just the **top 20%** of scored clients captures **{data['cap20']:.1f}%** of all subscribers.
            """
        )


# ==================================================
# 2. EDA INSIGHTS
# ==================================================
elif page == "EDA Insights":
    st.subheader("Exploratory Data Analysis")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best Job Segment", data["best_job"].title(), f"{data['best_job_rate']:.2f}% conv.")
    c2.metric("Student Rate", f"{data['student_rate']:.2f}%")
    c3.metric("Retired Rate", f"{data['retired_rate']:.2f}%")
    c4.metric("1 Call vs 4+ Calls", f"{data['rate_1call']:.2f}%", f"vs {data['rate_4plus']:.2f}% (4+)")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        contact_df = pd.DataFrame(
            {"Contact": ["Cellular", "Telephone"], "Rate": [data["cellular_rate"], data["telephone_rate"]]}
        )
        fig = px.bar(
            contact_df,
            x="Contact",
            y="Rate",
            text="Rate",
            color="Contact",
            color_discrete_map={"Cellular": TEAL, "Telephone": MUTED},
            title="Subscription Rate by Contact Channel (%)",
        )
        fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        fig.update_yaxes(range=[0, max(contact_df["Rate"]) * 1.25], title="Subscription Rate (%)")
        st.plotly_chart(style_chart(fig, height=360, show_legend=False), width="stretch")

    with col2:
        outcome_df = pd.DataFrame(
            {
                "Outcome": ["Previous Success", "Previous Failure"],
                "Rate": [data["poutcome_success_rate"], data["poutcome_failure_rate"]],
            }
        )
        fig = px.bar(
            outcome_df,
            x="Outcome",
            y="Rate",
            text="Rate",
            color="Outcome",
            color_discrete_map={"Previous Success": SLATE_BLUE, "Previous Failure": AMBER},
            title="Subscription Rate by Previous Campaign Outcome (%)",
        )
        fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        fig.update_yaxes(range=[0, max(outcome_df["Rate"]) * 1.2], title="Subscription Rate (%)")
        st.plotly_chart(style_chart(fig, height=360, show_legend=False), width="stretch")

    st.divider()

    # Chronological month ordering
    ordered_months = [m for m in MONTH_ORDER if m in data["month_rates"]]
    month_df = pd.DataFrame(
        {
            "Month": [m.title() for m in ordered_months],
            "Subscription Rate": [data["month_rates"][m] for m in ordered_months],
            "Calls": [data["month_calls"].get(m, 0) for m in ordered_months],
        }
    )

    fig = px.bar(
        month_df,
        x="Month",
        y="Subscription Rate",
        color="Subscription Rate",
        color_continuous_scale="Teal",
        hover_data={"Calls": ":,", "Subscription Rate": ":.2f"},
        text="Subscription Rate",
        title="Month-wise Subscription Rate (Chronological Order)",
    )
    fig.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_yaxes(range=[0, max(month_df["Subscription Rate"]) * 1.2], title="Subscription Rate (%)")
    st.plotly_chart(style_chart(fig, height=400, show_legend=False), width="stretch")

    st.warning(
        f"**Call Duration Leakage Note:** Subscribers had a median call duration of **{data['median_dur_yes']:.0f}s** "
        f"vs. **{data['median_dur_no']:.0f}s** for non-subscribers. Because duration is only known after a call ends, "
        "it is excluded from all production models."
    )


# ==================================================
# 3. MODEL COMPARISON
# ==================================================
elif page == "Model Comparison":
    st.subheader("Machine Learning Model Comparison")

    choice = st.selectbox(
        "Select evaluation suite",
        [
            "Realistic Model (Duration Excluded)",
            "Benchmark Model (Duration Included — Leakage Demo)",
            "Tuned Top Models (Realistic)",
        ],
    )

    if choice.startswith("Benchmark"):
        models = data["bench"]
    elif choice.startswith("Tuned"):
        models = data["tuned"]
    else:
        models = data["real"]

    df = pd.DataFrame(models)
    rename_map = {
        "model": "Model",
        "roc_auc": "ROC-AUC",
        "gini": "Gini",
        "pr_auc": "PR-AUC",
        "precision@0.5": "Precision @0.5",
        "recall@0.5": "Recall @0.5",
        "f1@0.5": "F1 @0.5",
        "accuracy@0.5": "Accuracy @0.5",
        "fit_s": "Fit Time (s)",
    }
    display_df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    st.dataframe(display_df.round(4), width="stretch", hide_index=True)

    if "ROC-AUC" in display_df.columns and "PR-AUC" in display_df.columns:
        melt_df = display_df.melt(
            id_vars="Model", value_vars=["ROC-AUC", "PR-AUC"], var_name="Metric", value_name="Score"
        )
        fig = px.bar(
            melt_df,
            x="Model",
            y="Score",
            color="Metric",
            barmode="group",
            text="Score",
            color_discrete_map={"ROC-AUC": SLATE_BLUE, "PR-AUC": TEAL},
            title=f"ROC-AUC vs PR-AUC — {choice}",
        )
        fig.update_traces(texttemplate="%{text:.3f}", textposition="outside")
        fig.update_yaxes(range=[0, 1.12], title="Score")
        st.plotly_chart(style_chart(fig, height=420), width="stretch")

    c1, c2 = st.columns(2)
    c1.metric("Best Benchmark Baseline (Leaky)", data["bench_best"], f"ROC-AUC {data['bench_best_auc']:.4f}")
    c2.metric("Best Tuned Realistic Model", data["prod_model"], f"ROC-AUC {data['prod_auc']:.4f}")


# ==================================================
# 4. MODEL EVALUATION
# ==================================================
elif page == "Model Evaluation":
    st.subheader("Tuned Production Model Evaluation")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Selected Model", data["prod_model"])
    c2.metric("ROC-AUC", f"{data['prod_auc']:.4f}")
    c3.metric("PR-AUC", f"{data['prod_pr']:.4f}")
    c4.metric("Gini Coefficient", f"{data['prod_gini']:.4f}")

    st.divider()

    features = data["top_features"]
    feature_df = pd.DataFrame(
        {"Feature": list(features.keys()), "Importance": list(features.values())}
    ).sort_values("Importance")

    fig = px.bar(
        feature_df,
        x="Importance",
        y="Feature",
        orientation="h",
        text="Importance",
        color="Importance",
        color_continuous_scale="Blues",
        title="Top Feature Importances (Duration-Free Model)",
    )
    fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
    fig.update_xaxes(range=[0, max(feature_df["Importance"]) * 1.18])
    st.plotly_chart(style_chart(fig, height=430, show_legend=False), width="stretch")

    st.divider()
    st.subheader("Directional Drivers (Logistic Regression Coefficients)")

    col_pos, col_neg = st.columns(2)
    with col_pos:
        pos_df = pd.DataFrame(
            {"Feature": list(data["lr_top_pos"].keys()), "Coefficient": list(data["lr_top_pos"].values())}
        ).sort_values("Coefficient")
        fig_pos = px.bar(
            pos_df, x="Coefficient", y="Feature", orientation="h", text="Coefficient",
            color_discrete_sequence=[TEAL], title="Top Positive Drivers (+)"
        )
        fig_pos.update_traces(texttemplate="%{text:+.3f}", textposition="outside")
        fig_pos.update_xaxes(range=[0, max(pos_df["Coefficient"]) * 1.25])
        st.plotly_chart(style_chart(fig_pos, height=340, show_legend=False), width="stretch")

    with col_neg:
        neg_df = pd.DataFrame(
            {"Feature": list(data["lr_top_neg"].keys()), "Coefficient": list(data["lr_top_neg"].values())}
        ).sort_values("Coefficient", ascending=False)
        fig_neg = px.bar(
            neg_df, x="Coefficient", y="Feature", orientation="h", text="Coefficient",
            color_discrete_sequence=[CORAL], title="Top Negative Drivers (-)"
        )
        fig_neg.update_traces(texttemplate="%{text:+.3f}", textposition="outside")
        fig_neg.update_xaxes(range=[min(neg_df["Coefficient"]) * 1.25, 0])
        st.plotly_chart(style_chart(fig_neg, height=340, show_legend=False), width="stretch")


# ==================================================
# 5. BUSINESS RECOMMENDATIONS
# ==================================================
elif page == "Business Recommendations":
    st.subheader("Business Recommendations & Decile Targeting")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Top 10% Capture", f"{data['cap10']:.2f}%")
    c2.metric("Top 20% Capture", f"{data['cap20']:.2f}%")
    c3.metric("Top 30% Capture", f"{data['cap30']:.2f}%")
    c4.metric("Top Decile Lift", f"{data['lift_d1']:.2f}x")

    st.divider()

    decile_df = pd.DataFrame(data["deciles"])
    decile_df["Decile Label"] = "D" + decile_df["decile"].astype(str)
    decile_df["Cumulative Capture (%)"] = decile_df["capture_%"].cumsum()

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=decile_df["Decile Label"],
            y=decile_df["conv_rate_%"],
            name="Conversion Rate (%)",
            marker_color=SLATE_BLUE,
            text=decile_df["conv_rate_%"].map(lambda v: f"{v:.1f}%"),
            textposition="outside",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=decile_df["Decile Label"],
            y=decile_df["Cumulative Capture (%)"],
            name="Cumulative Capture (%)",
            yaxis="y2",
            mode="lines+markers",
            line=dict(color=TEAL, width=3),
            marker=dict(size=8),
        )
    )
    fig.update_layout(
        title="Decile Conversion Rate vs. Cumulative Buyer Capture",
        yaxis=dict(title="Conversion Rate (%)", range=[0, max(decile_df["conv_rate_%"]) * 1.22]),
        yaxis2=dict(title="Cumulative Capture (%)", overlaying="y", side="right", range=[0, 110], showgrid=False),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(style_chart(fig, height=430), width="stretch")

    st.subheader("Actionable Strategy for the Marketing Team")
    recommendations = [
        ("1. Prioritize Top 20–30% Scored Prospects", f"Calling the top 20% captures {data['cap20']:.1f}% of subscribers, cutting wasted agent hours."),
        ("2. Prioritize Cellular Outreach", f"Cellular contacts convert at {data['cellular_rate']:.2f}% compared to {data['telephone_rate']:.2f}% for landline telephone."),
        ("3. Fast-Track Previous Campaign Converters", f"Clients with prior campaign success convert at {data['poutcome_success_rate']:.2f}% vs. {data['poutcome_failure_rate']:.2f}% for prior failures."),
        ("4. Cap Repeated Call Attempts", f"Single-call contacts convert at {data['rate_1call']:.2f}%, dropping to {data['rate_4plus']:.2f}% after 4+ calls."),
        ("5. Rebalance Monthly Campaign Volume", f"May carries heavy volume ({data['may_calls']:,} calls) at {data['may_rate']:.2f}% conversion, while Mar/Sep/Oct/Dec convert above 40%."),
        ("6. Tailor Offers to High-Yield Segments", f"Students ({data['student_rate']:.2f}%) and retirees ({data['retired_rate']:.2f}%) show strong subscription propensity."),
    ]
    r_col1, r_col2 = st.columns(2)
    for idx, (title, desc) in enumerate(recommendations):
        target_col = r_col1 if idx % 2 == 0 else r_col2
        target_col.markdown(
            f'<div class="rec-card"><strong>{title}</strong><span>{desc}</span></div>',
            unsafe_allow_html=True,
        )


# ==================================================
# 6. CHALLENGES & LIMITATIONS
# ==================================================
elif page == "Challenges & Limitations":
    st.subheader("Challenges, Mitigations & Limitations")

    challenges = [
        ("Class Imbalance", f"Only {data['overall_rate'] * 100:.2f}% of records are positive. Mitigated via Stratified CV, PR-AUC evaluation, and class weighting."),
        ("Post-Call Target Leakage (duration)", "Call duration is unknown before dialing. Excluded from all production pipelines while keeping a separate benchmark."),
        ("Sentinel Value (pdays = 999)", "999 encodes 'never contacted' rather than 999 days. Converted into a binary `never_contacted` flag plus cleaned `pdays`."),
        ("Hidden Missing Values ('unknown')", "Preserved 'unknown' as an explicit category instead of imputing, retaining CRM non-disclosure signal."),
        ("Duplicate Records", f"{data['dupes_dropped']} exact duplicate rows were removed prior to train/test splitting to prevent fold leakage."),
        ("Macroeconomic Collinearity", "Macro indicators (`emp.var.rate`, `euribor3m`, `nr.employed`) correlate strongly with each other and with campaign timing."),
    ]

    for heading, description in challenges:
        with st.expander(heading, expanded=False):
            st.write(description)

    st.divider()
    st.subheader("Economic Indicator Correlations with Subscription")

    corr = data["macro_corr"]
    corr_df = pd.DataFrame(
        {"Indicator": list(corr.keys()), "Correlation": list(corr.values())}
    ).sort_values("Correlation")
    corr_df["Direction"] = corr_df["Correlation"].apply(lambda x: "Positive" if x >= 0 else "Negative")

    fig = px.bar(
        corr_df,
        x="Correlation",
        y="Indicator",
        orientation="h",
        color="Direction",
        text="Correlation",
        color_discrete_map={"Positive": TEAL, "Negative": CORAL},
        title="Correlation of Macroeconomic Indicators with Target (y)",
    )
    fig.update_traces(texttemplate="%{text:+.3f}", textposition="outside")
    fig.update_xaxes(range=[min(corr_df["Correlation"]) * 1.25, max(0.15, max(corr_df["Correlation"]) * 1.5)])
    st.plotly_chart(style_chart(fig, height=360), width="stretch")


# ==================================================
# 7. DATA PREDICTION
# ==================================================
elif page == "Data Prediction":
    st.subheader("Live Pre-Call Customer Scoring")
    st.markdown(
        '<div class="section-note">'
        "Enter pre-call customer and campaign details below to estimate term-deposit subscription "
        "propensity using the saved, duration-free calibrated XGBoost pipeline."
        "</div>",
        unsafe_allow_html=True,
    )

    try:
        bundle = load_model_bundle()
        model = bundle["model"]
        feature_columns = bundle["feature_columns"]
    except Exception as error:
        st.error(f"Unable to load the prediction model: {error}")
    else:
        with st.form("prediction_form"):
            st.markdown("#### 1. Client Demographics & Credit Profile")
            c1, c2, c3 = st.columns(3)
            with c1:
                age = st.number_input("Age", min_value=18, max_value=100, value=40)
                job = st.selectbox(
                    "Job",
                    ["admin.", "blue-collar", "entrepreneur", "housemaid",
                     "management", "retired", "self-employed", "services",
                     "student", "technician", "unemployed", "unknown"],
                )
            with c2:
                marital = st.selectbox("Marital Status", ["married", "single", "divorced", "unknown"])
                education = st.selectbox(
                    "Education",
                    ["university.degree", "high.school", "professional.course",
                     "basic.9y", "basic.6y", "basic.4y", "illiterate", "unknown"],
                )
            with c3:
                default = st.selectbox("Credit in Default", ["no", "unknown", "yes"])
                housing = st.selectbox("Housing Loan", ["yes", "no", "unknown"])
                loan = st.selectbox("Personal Loan", ["no", "yes", "unknown"])

            st.markdown("#### 2. Current Campaign & Contact Timing")
            c4, c5, c6 = st.columns(3)
            with c4:
                contact = st.selectbox("Contact Channel", ["cellular", "telephone"])
                campaign = st.number_input("Contacts in Current Campaign", min_value=1, max_value=56, value=1)
            with c5:
                month = st.selectbox("Contact Month", MONTH_ORDER, index=2)
                day_of_week = st.selectbox("Day of Week", ["mon", "tue", "wed", "thu", "fri"])
            with c6:
                threshold = st.slider(
                    "Decision Threshold",
                    min_value=0.05,
                    max_value=0.95,
                    value=0.35,
                    step=0.01,
                    help="Lower thresholds capture more subscribers at the cost of more calls.",
                )

            st.markdown("#### 3. Previous Campaign History")
            c7, c8, c9 = st.columns(3)
            with c7:
                prev_status = st.selectbox(
                    "Previously Contacted Before?",
                    ["No (Never contacted)", "Yes (Contacted previously)"],
                )
            with c8:
                days_since_last = st.number_input(
                    "Days Since Last Contact (if Yes)",
                    min_value=0,
                    max_value=998,
                    value=6,
                    help="Used only if the client was contacted in a prior campaign.",
                )
            with c9:
                previous = st.number_input("Previous Campaign Contacts", min_value=0, max_value=7, value=0)
                poutcome = st.selectbox("Previous Campaign Outcome", ["nonexistent", "failure", "success"])

            submitted = st.form_submit_button(
                "Predict Subscription Propensity",
                type="primary",
                width="stretch",
            )

        if submitted:
            never_contacted = 1 if prev_status.startswith("No") else 0
            pdays_transformed = 0 if never_contacted == 1 else int(days_since_last)

            customer = pd.DataFrame(
                [{
                    "age": int(age),
                    "campaign": min(int(campaign), 10),
                    "pdays": pdays_transformed,
                    "previous": int(previous),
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
                    "poutcome": poutcome,
                }],
                columns=feature_columns,
            )

            try:
                probability = float(model.predict_proba(customer)[0, 1])
                subscribed = probability >= threshold

                st.divider()
                p1, p2, p3 = st.columns(3)
                p1.metric("Subscription Probability", f"{probability:.2%}")
                p2.metric("Active Threshold", f"{threshold:.0%}")
                p3.metric(
                    "Recommended Action",
                    "Call — High Propensity" if subscribed else "Skip — Low Priority",
                )

                st.progress(min(max(probability, 0.0), 1.0))

                if subscribed:
                    st.success(
                        f"Client score ({probability:.2%}) meets or exceeds the {threshold:.0%} threshold. "
                        "Prioritize this customer for outbound dialing."
                    )
                else:
                    st.info(
                        f"Client score ({probability:.2%}) is below the {threshold:.0%} threshold. "
                        "De-prioritize when call-center capacity is constrained."
                    )
            except Exception as error:
                st.error(f"Prediction failed: {error}")


# --------------------------------------------------
# FOOTER
# --------------------------------------------------
st.divider()
st.caption("Portuguese Bank Term Deposit Prediction |Production Dashboard")
