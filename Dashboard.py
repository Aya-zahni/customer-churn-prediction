import pandas as pd
import numpy as np
import joblib
import shap
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from streamlit_option_menu import option_menu

st.set_page_config(
    page_title="Customer Churn Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
    <style>
    /* Hide default sidebar */
    section[data-testid="stSidebar"] { display: none; }
    div.block-container { padding-top: 1.2rem; }

    /* Center the logo block */
    .logo-container {
        text-align: center;
        margin-bottom: 18px;
        margin-top: 8px;
    }

    /* Style for the centered nav pill container */
    div[data-testid="stHorizontalBlock"] > div:nth-child(2) {
        display: flex;
        justify-content: center;
    }

    /* Override option_menu container to look like a floating pill */
    .nav-pill .nav {
        background: rgba(31, 41, 55, 0.6) !important;
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        border: 1px solid rgba(75, 85, 99, 0.4) !important;
        border-radius: 14px !important;
        padding: 6px !important;
        box-shadow: 0 4px 24px rgba(0,0,0,0.3), inset 0 1px 0 rgba(255,255,255,0.05) !important;
    }

    /* Active tab styling */
    .nav-pill .nav-link.active {
        background: linear-gradient(135deg, #374151, #4b5563) !important;
        color: #ffffff !important;
        font-weight: 600 !important;
        box-shadow: 0 2px 8px rgba(0,0,0,0.3) !important;
        position: relative;
    }

    /* Subtle glow underline on active tab */
    .nav-pill .nav-link.active::after {
        content: '';
        position: absolute;
        bottom: 2px;
        left: 20%;
        right: 20%;
        height: 2px;
        background: linear-gradient(90deg, transparent, #6366f1, transparent);
        border-radius: 2px;
    }

    /* Inactive tab hover */
    .nav-pill .nav-link:not(.active):hover {
        background: rgba(75, 85, 99, 0.3) !important;
        color: #d1d5db !important;
    }

    /* Gradient divider */
    .gradient-divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, #2a2a2a, transparent);
        border: none;
        margin: 28px 0 20px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# Centered Logo
# ==========================================
st.markdown(
    """
    <div class="logo-container">
        <div style="display:inline-flex;align-items:center;gap:10px;">
            <div style="width:32px;height:32px;border-radius:8px;background:linear-gradient(135deg,#6366f1,#8b5cf6);display:flex;align-items:center;justify-content:center;font-size:16px;"></div>
            <div style="text-align:left;">
                <div style="font-size:22px;font-weight:700;color:#ffffff;letter-spacing:-0.3px;"></div>
                <div style="font-size:12px;color:#6b7280;font-weight:500;"></div>
            </div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# Centered Navigation Pill
# ==========================================
# Use empty columns to center the nav menu
_, nav_col, _ = st.columns([1, 2.5, 1])

with nav_col:
    page = option_menu(
        menu_title=None,
        options=["Dashboard", "Analytics", "What-if Simulator"],
        icons=["speedometer2", "bar-chart-line", "sliders"],
        default_index=0,
        orientation="horizontal",
        styles={
            "container": {
                "padding": "0px",
                "background-color": "transparent",
                "border": "none",
                "border-radius": "14px",
            },
            "icon": {"color": "#9ca3af", "font-size": "15px"},
            "nav-link": {
                "font-size": "14px",
                "color": "#9ca3af",
                "text-align": "center",
                "margin": "0px 2px",
                "padding": "10px 20px",
                "border-radius": "10px",
                "--hover-color": "transparent",
            },
            "nav-link-selected": {
                "background-color": "transparent",
                "color": "#ffffff",
                "font-weight": "600",
            },
        },
    )

# Add CSS class to the nav container via markdown trick
st.markdown(
    """
    <script>
    // Add custom class to the option_menu container for targeted styling
    var navContainer = document.querySelector('.nav');
    if (navContainer && !navContainer.classList.contains('nav-pill')) {
        navContainer.classList.add('nav-pill');
    }
    </script>
    """,
    unsafe_allow_html=True,
)

# ==========================================
# Gradient Divider
# ==========================================
st.markdown("<hr class='gradient-divider'>", unsafe_allow_html=True)

#======================================================================
#Chargement des données (cached — loads once, not on every interaction)
#======================================================================
@st.cache_data
def load_data():
        return pd.read_parquet("processed/telco_customer_churn_clean.parquet")

@st.cache_resource
def load_model_and_explainer():
        model = joblib.load("notbooks/xgboost_smote_model.pkl")
        X = joblib.load("notbooks/X_encoded.pkl")
        explainer = shap.TreeExplainer(model)
        return model, X, explainer

df = load_data()
model, X, explainer = load_model_and_explainer()

#==========================================
# Scoring
#==========================================
probabilities = model.predict_proba(X)[:, 1]
df = df.copy()
df["Churn_Probability"] = probabilities


#========================================
# Page 1: Dashboard
#========================================

if page == "Dashboard":

    st.title("Customer Churn Dashboard")
    st.caption("Live risk scoring across the active customer base, powered by the XGBoost + SHAP model.")

    def risk_tier(p):
        if p >= 0.6:
            return "High"
        elif p >= 0.3:
            return "Medium"
        return "Low"

    df["Risk_Tier"] = df["Churn_Probability"].apply(risk_tier)

    RISK_COLORS = {"High": "#e24b4a", "Medium": "#eda100", "Low": "#1baf7a"}

    #=====================================================================
    # KPI cards (custom styled — matches dark theme, adds an at-risk count)
    #=======================================================================
    active_customers = len(df)
    churn_rate = (df["Churn"] == "Yes").mean() * 100
    mrr_at_risk = (df["MonthlyCharges"] * df["Churn_Probability"]).sum()
    total_mrr = df["MonthlyCharges"].sum()
    high_risk_count = (df["Risk_Tier"] == "High").sum()

    def kpi_card(label, value, sub=None, accent="#ffffff"):
        sub_html = f'<div style="font-size:12px;color:#8a8a8a;margin-top:4px;">{sub}</div>' if sub else ""
        return f"""
        <div style="background:#1a1a1a;border:1px solid #2a2a2a;border-radius:10px;
                    padding:16px 18px;">
            <div style="font-size:13px;color:#a0a0a0;margin-bottom:6px;">{label}</div>
            <div style="font-size:26px;font-weight:600;color:{accent};">{value}</div>
            {sub_html}
        </div>
        """

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        st.markdown(kpi_card("Active customers", f"{active_customers:,}"), unsafe_allow_html=True)
    with k2:
        st.markdown(
            kpi_card("Monthly churn rate", f"{churn_rate:.1f}%",
                      accent="#e24b4a" if churn_rate > 20 else "#ffffff"),
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            kpi_card("MRR at risk", f"${mrr_at_risk:,.0f}",
                      sub=f"{mrr_at_risk / total_mrr:.0%} of total MRR", accent="#eda100"),
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            kpi_card("High-risk customers", f"{high_risk_count:,}",
                      sub="probability ≥ 60%", accent="#e24b4a"),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

    #==================================================================
    # Cohort retention heatmap (proxy — see caption for the assumption)
    #==================================================================
    st.subheader("Cohort retention (estimated)")

    cohort_df = df.copy()
    today_anchor = pd.Timestamp.today().normalize().replace(day=1)
    cohort_df["Signup_Quarter"] = (
        today_anchor - pd.to_timedelta(cohort_df["tenure"] * 30, unit="D")
    ).dt.to_period("Q").astype(str)

    max_tenure_q = int(np.ceil(cohort_df["tenure"].max() / 3))
    horizons = list(range(0, min(max_tenure_q, 12) + 1))  # cap at 12 quarters for readability

    cohorts_sorted = sorted(cohort_df["Signup_Quarter"].unique())[-10:]  # last 10 cohorts

    retention_matrix = [] 
    for cohort in cohorts_sorted:
        group = cohort_df[cohort_df["Signup_Quarter"] == cohort]
        size = len(group)
        row = []
        for q in horizons:
            eligible = group[group["tenure"] >= q * 3]
            if len(eligible) == 0:
                row.append(None)
                continue
            still_active = eligible[(eligible["Churn"] == "No") | (eligible["tenure"] > q * 3)]
            row.append(len(still_active) / size * 100 if size else None)
        retention_matrix.append(row)

    retention_arr = np.array(retention_matrix, dtype=float)

    fig_cohort = go.Figure(
        data=go.Heatmap(
            z=retention_arr,
            x=[f"Q{q}" for q in horizons],
            y=cohorts_sorted,
            colorscale="RdYlGn",
            zmin=0,
            zmax=100,
            text=retention_arr,
            texttemplate="%{text:.0f}%",
            textfont={"size": 11, "color": "white"},
            hovertemplate="Cohort %{y} · %{x} after signup<br>Retention: %{z:.0f}%<extra></extra>",
            colorbar=dict(title="Retention", ticksuffix="%"),
            xgap=3,
            ygap=3,
        )
    )
    fig_cohort.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=10, r=10, t=10, b=10),
        height=380,
        xaxis_title="Quarters since estimated signup",
        yaxis_title="Estimated signup cohort",
    )
    st.plotly_chart(fig_cohort, use_container_width=True)

    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)

    #==========================================
    # Filters
    #==========================================
    st.subheader("Customers at highest risk of churn")

    f1, f2, f3 = st.columns(3)
    with f1:
        contract_filter = st.selectbox(
            "Contract", ["All"] + sorted(df["Contract"].unique().tolist())
        )
    with f2:
        internet_filter = st.selectbox(
            "Internet service", ["All"] + sorted(df["InternetService"].unique().tolist())
        )
    with f3:
        min_probability = st.slider("Minimum churn probability", 0.0, 1.0, 0.5, 0.05)

    filtered_df = df.copy()
    if contract_filter != "All":
        filtered_df = filtered_df[filtered_df["Contract"] == contract_filter]
    if internet_filter != "All":
        filtered_df = filtered_df[filtered_df["InternetService"] == internet_filter]
    filtered_df = filtered_df[filtered_df["Churn_Probability"] >= min_probability]
    filtered_df = filtered_df.sort_values("Churn_Probability", ascending=False)

    if filtered_df.empty:
        st.info("No customers match these filters. Try lowering the minimum probability.")
    else:
        display_df = filtered_df[[
            "customerID", "Contract", "InternetService", "MonthlyCharges",
            "Churn_Probability", "Risk_Tier",
        ]].rename(columns={
            "customerID": "Customer ID",
            "MonthlyCharges": "Monthly charges",
            "Churn_Probability": "Churn probability",
            "Risk_Tier": "Risk",
        })

        st.dataframe(
            display_df.style
                .format({"Monthly charges": "${:.2f}", "Churn probability": "{:.1%}"})
                .background_gradient(subset=["Churn probability"], cmap="Reds"),
            use_container_width=True,
            height=360,
        )

        st.caption(f"{len(filtered_df):,} customers match the current filters.")

        #==========================================
        # Customer detail + SHAP drivers
        #==========================================
        st.subheader("Explain a customer")

        selected_customer = st.selectbox("Choose a customer ID", filtered_df["customerID"])

        customer_index = filtered_df[filtered_df["customerID"] == selected_customer].index[0]
        customer_data = X.loc[[customer_index]]
        customer_row = df.loc[customer_index]

        shap_values = explainer.shap_values(customer_data)
        shap_row = shap_values[0] if not isinstance(shap_values, list) else shap_values[1][0]

        shap_series = pd.Series(shap_row, index=X.columns)
        top_drivers = shap_series.reindex(
            shap_series.abs().sort_values(ascending=False).index
        ).head(5)

        c1, c2 = st.columns([1, 2])
        with c1:
            st.markdown(
                kpi_card("Churn probability", f"{customer_row['Churn_Probability']:.1%}",
                         accent=RISK_COLORS[customer_row["Risk_Tier"]]),
                unsafe_allow_html=True,
            )
            st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
            st.markdown(
                kpi_card("Risk tier", customer_row["Risk_Tier"],
                         accent=RISK_COLORS[customer_row["Risk_Tier"]]),
                unsafe_allow_html=True,
            )
            st.write(f"**Monthly charges:** ${customer_row['MonthlyCharges']:.2f}")
            st.write(f"**Contract:** {customer_row['Contract']}")

        with c2:
            driver_df = pd.DataFrame({
                "Feature": top_drivers.index,
                "SHAP value": top_drivers.values,
            })
            driver_df["Direction"] = np.where(
                driver_df["SHAP value"] > 0, "Increases risk", "Reduces risk"
            )

            fig_shap = px.bar(
                driver_df.sort_values("SHAP value"),
                x="SHAP value", y="Feature", color="Direction", orientation="h",
                color_discrete_map={"Increases risk": "#e24b4a", "Reduces risk": "#1baf7a"},
            )
            fig_shap.update_layout(
                template="plotly_dark",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                margin=dict(l=10, r=10, t=10, b=10),
                height=300,
                legend_title_text="",
            )
            st.plotly_chart(fig_shap, use_container_width=True)

#============================================
#Page2: Analytics
#============================================
elif page == "Analytics":

    st.title("Analytics")
    st.caption(
        "Red indicates higher churn risk, while green indicates better customer retention."
    )

    #==========================================
    # Chargement des données
    #==========================================
    df = pd.read_parquet("processed/telco_customer_churn_clean.parquet")
    model = joblib.load("notbooks/xgboost_smote_model.pkl")
    X = joblib.load("notbooks/X_encoded.pkl")

    #=======================================
    # Préparation des données
    #=======================================
    analytics_df = df.copy()

    analytics_df["Tenure Group"] = pd.cut(
        analytics_df["tenure"],
        bins=[0, 12, 24, 36, 48, 60, 72],
        labels=["0-12", "13-24", "25-36", "37-48", "49-60", "61-72"],
        include_lowest=True,
    )
    analytics_df["Churn_Binary"] = (analytics_df["Churn"] == "Yes").astype(int)

    #==========================================
    # Pivot table
    #==========================================
    pivot_table = analytics_df.pivot_table(
        values="Churn_Binary",
        index="Contract",
        columns="Tenure Group",
        aggfunc="mean",
        observed=True,
    ) * 100

    # also compute the underlying customer count per cell, for the tooltip
    count_table = analytics_df.pivot_table(
        values="Churn_Binary",
        index="Contract",
        columns="Tenure Group",
        aggfunc="count",
        observed=True,
    )

    #==========================================
    # Heatmap (Plotly — matches dark theme, interactive)
    #==========================================
    fig = go.Figure(
        data=go.Heatmap(
            z=pivot_table.values,
            x=pivot_table.columns.astype(str),
            y=pivot_table.index.astype(str),
            colorscale="RdYlGn_r",
            zmin=0,
            zmax=max(50, pivot_table.values.max()),
            text=pivot_table.values,
            texttemplate="%{text:.1f}%",
            textfont={"size": 13, "color": "white"},
            customdata=count_table.values,
            hovertemplate=(
                "<b>%{y}</b> · tenure %{x} months<br>"
                "Churn rate: %{z:.1f}%<br>"
                "Customers: %{customdata}"
                "<extra></extra>"
            ),
            colorbar=dict(title="Churn rate (%)", ticksuffix="%"),
            xgap=3,
            ygap=3,
        )
    )

    fig.update_layout(
        title="Churn rate by contract and tenure group",
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(size=13),
        margin=dict(l=10, r=10, t=50, b=10),
        height=380,
        xaxis_title="Tenure (months)",
        yaxis_title=None,
    )

    st.plotly_chart(fig, use_container_width=True)

#=======================================================
# Page 3: What-if Simulator
#=======================================================
elif page == "What-if Simulator":

    st.title("What-if Simulator")
    st.caption(
        "Adjust a customer's profile and watch the predicted churn probability "
        "update instantly — no button required."
    )
    st.divider()

    #==========================================
    # Chargement des données (cached — shared pattern with other pages)
    #==========================================
    @st.cache_data
    def load_data():
        return pd.read_parquet("processed/telco_customer_churn_clean.parquet")

    @st.cache_resource
    def load_model():
        model = joblib.load("notbooks/xgboost_smote_model.pkl")
        X = joblib.load("notbooks/X_encoded.pkl")
        return model, X

    df = load_data()
    model, X = load_model()

    if "Churn_Probability" not in df.columns:
        df = df.copy()
        df["Churn_Probability"] = model.predict_proba(X)[:, 1]

    RISK_COLORS = {"High": "#e24b4a", "Medium": "#eda100", "Low": "#1baf7a"}

    def risk_tier(p):
        if p >= 0.6:
            return "High"
        elif p >= 0.3:
            return "Medium"
        return "Low"

    #==========================================
    # Select customer
    #==========================================
    st.subheader("1 · Select a customer")

    selected_customer = st.selectbox("Customer ID", df["customerID"].tolist())

    customer_data = df[df["customerID"] == selected_customer].iloc[0]
    customer_index = df[df["customerID"] == selected_customer].index[0]
    baseline_encoded = X.loc[[customer_index]].copy()
    current_probability = float(customer_data["Churn_Probability"])

    profile_cols = st.columns(4)
    profile_cols[0].markdown(f"**Contract**  \n{customer_data['Contract']}")
    profile_cols[1].markdown(f"**Tech support**  \n{customer_data['TechSupport']}")
    profile_cols[2].markdown(f"**Monthly charges**  \n${customer_data['MonthlyCharges']:.2f}")
    profile_cols[3].markdown(f"**Tenure**  \n{int(customer_data['tenure'])} months")

    st.divider()

    #==========================================
    # Modify features
    #==========================================
    st.subheader("2 · Modify features")

    contract_options = ["Month-to-month", "One year", "Two year"]
    tech_options = ["No", "Yes"]

    left, right = st.columns(2)
    with left:
        new_contract = st.selectbox(
            "Contract", contract_options,
            index=contract_options.index(customer_data["Contract"]),
        )
        new_tech = st.selectbox(
            "Tech support", tech_options,
            index=tech_options.index(customer_data["TechSupport"]),
        )
    with right:
        new_monthly = st.slider(
            "Monthly charges ($)", min_value=0.0, max_value=150.0,
            value=float(customer_data["MonthlyCharges"]), step=1.0,
        )
        new_tenure = st.slider(
            "Tenure (months)", min_value=0, max_value=72,
            value=int(customer_data["tenure"]), step=1,
        )

    st.divider()

    #==========================================
    # Build the simulated feature vector (recomputed live on every change)
    #==========================================
    simulated_encoded = baseline_encoded.copy()
    simulated_encoded["MonthlyCharges"] = new_monthly
    simulated_encoded["tenure"] = new_tenure

    if "TechSupport_Yes" in simulated_encoded.columns:
        simulated_encoded["TechSupport_Yes"] = 1 if new_tech == "Yes" else 0

    contract_cols = [c for c in simulated_encoded.columns if c.startswith("Contract_")]
    for col in contract_cols:
        simulated_encoded[col] = 0
    target_contract_col = f"Contract_{new_contract}"
    if target_contract_col in simulated_encoded.columns:
        simulated_encoded[target_contract_col] = 1
    # if new_contract == "Month-to-month" and it was dropped during one-hot encoding,
    # leaving all Contract_* columns at 0 correctly represents the baseline category.

    new_probability = float(model.predict_proba(simulated_encoded)[0][1])
    delta = new_probability - current_probability

    #==========================================
    # Results — live gauge + comparison
    #==========================================
    st.subheader("3 · Prediction results")

    g1, g2 = st.columns([1, 1])

    with g1:
        fig_gauge = go.Figure(
            go.Indicator(
                mode="gauge+number+delta",
                value=new_probability * 100,
                number={"suffix": "%", "font": {"size": 40}},
                delta={
                    "reference": current_probability * 100,
                    "increasing": {"color": "#e24b4a"},
                    "decreasing": {"color": "#1baf7a"},
                    "suffix": " pts",
                },
                gauge={
                    "axis": {"range": [0, 100], "tickcolor": "#8a8a8a"},
                    "bar": {"color": RISK_COLORS[risk_tier(new_probability)]},
                    "bgcolor": "rgba(0,0,0,0)",
                    "steps": [
                        {"range": [0, 30], "color": "rgba(27,175,122,0.25)"},
                        {"range": [30, 60], "color": "rgba(237,161,0,0.25)"},
                        {"range": [60, 100], "color": "rgba(226,75,74,0.25)"},
                    ],
                },
                title={"text": "Simulated churn probability", "font": {"size": 14}},
            )
        )
        fig_gauge.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=300,
            margin=dict(l=20, r=20, t=50, b=10),
        )
        st.plotly_chart(fig_gauge, use_container_width=True)

    with g2:
        fig_compare = go.Figure()
        fig_compare.add_trace(go.Bar(
            x=["Current", "Simulated"],
            y=[current_probability * 100, new_probability * 100],
            marker_color=[
                RISK_COLORS[risk_tier(current_probability)],
                RISK_COLORS[risk_tier(new_probability)],
            ],
            text=[f"{current_probability:.1%}", f"{new_probability:.1%}"],
            textposition="outside",
            width=0.5,
        ))
        fig_compare.update_layout(
            template="plotly_dark",
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            height=300,
            margin=dict(l=20, r=20, t=50, b=10),
            yaxis=dict(title="Churn probability (%)", range=[0, max(100, (max(current_probability, new_probability) * 100) + 15)]),
            title={"text": "Before vs after", "font": {"size": 14}},
            showlegend=False,
        )
        st.plotly_chart(fig_compare, use_container_width=True)

    m1, m2, m3 = st.columns(3)
    m1.metric("Current probability", f"{current_probability:.1%}")
    m2.metric("Simulated probability", f"{new_probability:.1%}", delta=f"{delta:+.1%}", delta_color="inverse")
    m3.metric("Risk tier", risk_tier(new_probability))

    if delta > 0.01:
        st.warning("These changes **increase** the customer's churn risk.")
    elif delta < -0.01:
        st.success("These changes **reduce** the customer's churn risk.")
    else:
        st.info("These changes have little to no effect on churn probability.")

        