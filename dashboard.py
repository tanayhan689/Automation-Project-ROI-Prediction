"""
dashboard.py
============
Streamlit interactive dashboard for the Automation ROI Prediction project.

Run:
    cd automation_roi_ml
    streamlit run src/dashboard.py
"""

import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split

from src.preprocessing import (
    load_data, engineer_features, get_feature_matrix,
    split_by_status, TARGET
)
from src.models import (
    evaluate_models, train_final_model, test_set_metrics,
    get_feature_importance, save_model, load_model
)
from src.visualize import (
    plot_actual_vs_predicted, plot_feature_importance,
    plot_roi_by_category, plot_target_distribution
)

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Automation ROI Predictor",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .hero { background: linear-gradient(135deg,#1A237E,#1565C0);
            color:white; padding:28px 32px; border-radius:12px; margin-bottom:20px; }
    .hero h1 { font-size:2rem; margin:0 0 6px 0; }
    .hero p  { margin:0; opacity:.85; font-size:1rem; }
    .kpi-card { background:#F5F7FF; border-left:4px solid #1565C0;
                border-radius:8px; padding:14px 18px; text-align:center; }
    .kpi-val  { font-size:1.8rem; font-weight:800; color:#1A237E; }
    .kpi-lbl  { font-size:.78rem; color:#546E7A; margin-top:2px; }
    .section  { font-size:1.15rem; font-weight:700; color:#1A237E;
                border-bottom:2px solid #E3F2FD; padding-bottom:4px; margin:20px 0 10px; }
    .tag-green  { background:#E8F5E9; color:#2E7D32; border-radius:4px; padding:2px 8px; font-size:.8rem; }
    .tag-orange { background:#FFF3E0; color:#E65100; border-radius:4px; padding:2px 8px; font-size:.8rem; }
    .tag-red    { background:#FFEBEE; color:#C62828; border-radius:4px; padding:2px 8px; font-size:.8rem; }
</style>
""", unsafe_allow_html=True)

# ── Data & model loading (cached) ─────────────────────────────────────────────
DATA_PATH  = os.path.join(os.path.dirname(__file__), '..', 'data', 'automation_projects.csv')
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models', 'best_model.pkl')

@st.cache_data(show_spinner="Loading and engineering features…")
def get_data():
    df_raw = load_data(DATA_PATH)
    df     = engineer_features(df_raw)
    return df

@st.cache_resource(show_spinner="Training model (first run only)…")
def get_model(df):
    df_train_full, df_active = split_by_status(df)
    X_all, y_all = get_feature_matrix(df_train_full, encode=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X_all, y_all, test_size=0.2, random_state=42)
    model = train_final_model(X_tr, y_tr, model_name="Gradient Boosting")
    metrics = test_set_metrics(model, X_te, y_te)
    imp_df  = get_feature_importance(model, X_all.columns.tolist())
    return model, metrics, imp_df, X_all.columns.tolist()

df = get_data()
model, metrics, imp_df, feature_names = get_model(df)

# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🎛️ Filters")
    sel_status = st.multiselect(
        "Project Status",
        options=sorted(df["project_status"].unique()),
        default=sorted(df["project_status"].unique()),
    )
    sel_industry = st.multiselect(
        "Industry",
        options=sorted(df["industry"].unique()),
        default=sorted(df["industry"].unique()),
    )
    sel_ai = st.multiselect(
        "AI Enabled",
        options=[0, 1], format_func=lambda x: "Yes" if x else "No",
        default=[0, 1],
    )
    roi_range = st.slider(
        "ROI Range (%)",
        float(df["roi_percent"].min()),
        float(df["roi_percent"].max()),
        (float(df["roi_percent"].min()), float(df["roi_percent"].max())),
    )
    st.markdown("---")
    st.markdown("## 🔮 Predict ROI")
    st.caption("Enter project parameters to get an instant ROI estimate.")
    p_robots      = st.number_input("Robots Deployed",          1,   200,  20)
    p_budget      = st.number_input("Budget (USD)",          5000, 2000000, 150000, step=10000)
    p_savings     = st.number_input("Expected Annual Savings (USD)", 1000, 5000000, 250000, step=10000)
    p_hours       = st.number_input("Employee Hours Saved / yr",     100,  600000,  50000, step=1000)
    p_ai          = st.selectbox("AI Enabled",          ["Yes","No"])
    p_cloud       = st.selectbox("Cloud Deployment",    ["Yes","No"])
    p_auto_type   = st.selectbox("Automation Type",     sorted(df["automation_type"].unique()))
    p_industry    = st.selectbox("Industry",            sorted(df["industry"].unique()))
    p_dept        = st.selectbox("Department",          sorted(df["department"].unique()))
    p_country     = st.selectbox("Country",             sorted(df["country"].unique()))
    p_partner     = st.selectbox("Implementation Partner", sorted(df["implementation_partner"].unique()))
    predict_btn   = st.button("🔮 Predict ROI", use_container_width=True, type="primary")
    st.markdown("---")
    st.caption("**PhD Portfolio Project**  \nAutomation ROI Prediction  \n50,000 global projects")

# ── Apply filters ──────────────────────────────────────────────────────────────
mask = (
    df["project_status"].isin(sel_status) &
    df["industry"].isin(sel_industry) &
    df["ai_enabled"].isin(sel_ai) &
    df["roi_percent"].between(*roi_range)
)
dff = df[mask].copy()

# ── Hero ───────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
  <h1>🤖 Automation ROI Prediction Dashboard</h1>
  <p>Machine Learning model trained on 50,000 global automation projects across 56 countries &amp; 26 industries</p>
</div>
""", unsafe_allow_html=True)

# ── KPI row ────────────────────────────────────────────────────────────────────
k1, k2, k3, k4, k5 = st.columns(5)
kpis = [
    (k1, f"{len(dff):,}",             "Projects in view"),
    (k2, f"{dff['roi_percent'].mean():.1f}%",  "Mean ROI"),
    (k3, f"{metrics['R2']:.3f}",       "Model R² Score"),
    (k4, f"{metrics['MAE']:.1f}%",     "Model MAE"),
    (k5, f"{dff['budget_usd'].sum()/1e9:.1f}B", "Total Budget (USD)"),
]
for col, val, lbl in kpis:
    col.markdown(f"""<div class="kpi-card"><div class="kpi-val">{val}</div>
    <div class="kpi-lbl">{lbl}</div></div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Prediction result ──────────────────────────────────────────────────────────
if predict_btn:
    import warnings
    warnings.filterwarnings("ignore")

    pred_input = pd.DataFrame([{
        "project_id": "NEW", "company_id": "NEW",
        "project_name": "User Input", "project_status": "Active",
        "automation_type": p_auto_type, "department": p_dept,
        "industry": p_industry, "country": p_country,
        "implementation_partner": p_partner,
        "robots_deployed": p_robots, "budget_usd": p_budget,
        "annual_savings_usd": p_savings, "employee_hours_saved": p_hours,
        "ai_enabled": "Yes" if p_ai == "Yes" else "No",
        "cloud_deployment": "Yes" if p_cloud == "Yes" else "No",
        "start_date": "2024-01-01", "completion_date": None,
    }])
    pred_eng = engineer_features(pred_input)
    # Align with training matrix
    df_train_full, _ = split_by_status(df)
    X_ref, _ = get_feature_matrix(df_train_full, encode=True)
    X_pred, _ = get_feature_matrix(pred_eng, encode=True)
    X_pred = X_pred.reindex(columns=X_ref.columns, fill_value=0)
    predicted_roi = float(model.predict(X_pred)[0])

    roi_pct = predicted_roi
    tag_color = "green" if roi_pct > 200 else "orange" if roi_pct > 100 else "red"
    st.success(f"**Predicted ROI: {roi_pct:.1f}%** — "
               f"{'🟢 High ROI' if roi_pct > 200 else '🟡 Medium ROI' if roi_pct > 100 else '🔴 Low ROI'}")

# ── Main content ───────────────────────────────────────────────────────────────
tab1, tab2, tab3, tab4 = st.tabs(["📊 EDA", "🏆 Model Performance", "🔑 Feature Importance", "🔍 Project Explorer"])

# ── Tab 1: EDA ─────────────────────────────────────────────────────────────────
with tab1:
    st.markdown('<div class="section">Target Distribution & Category Analysis</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        ax.hist(dff["roi_percent"], bins=50, color="#1565C0", edgecolor="white", alpha=0.85, density=True)
        dff["roi_percent"].plot.kde(ax=ax, color="#1A237E", linewidth=2)
        ax.axvline(dff["roi_percent"].mean(), color="#C62828", ls="--", lw=2,
                   label=f"Mean {dff['roi_percent'].mean():.1f}%")
        ax.set_xlabel("ROI (%)"); ax.set_ylabel("Density")
        ax.set_title("ROI Distribution", fontweight="bold")
        ax.legend(fontsize=8)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    with c2:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        top_at = dff.groupby("automation_type")["roi_percent"].mean().sort_values(ascending=False).head(10)
        colors = plt.cm.Blues(np.linspace(0.4, 0.9, len(top_at)))
        ax.barh(top_at.index[::-1], top_at.values[::-1], color=colors[::-1], edgecolor="white")
        ax.set_xlabel("Mean ROI (%)"); ax.set_title("Mean ROI by Automation Type", fontweight="bold")
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=8)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    c3, c4 = st.columns(2)
    with c3:
        fig, ax = plt.subplots(figsize=(6, 4))
        ind_roi = dff.groupby("industry")["roi_percent"].mean().sort_values().tail(12)
        clrs = ["#C62828" if v > 200 else "#1565C0" for v in ind_roi]
        ax.barh(ind_roi.index, ind_roi.values, color=clrs, edgecolor="white")
        ax.axvline(dff["roi_percent"].mean(), color="#546E7A", ls="--", lw=1.5, label="Overall mean")
        ax.set_xlabel("Mean ROI (%)"); ax.set_title("Mean ROI by Industry", fontweight="bold")
        ax.legend(fontsize=8)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=7.5)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

    with c4:
        fig, ax = plt.subplots(figsize=(6, 4))
        pivot = dff.pivot_table(index="ai_enabled", columns="cloud_deployment",
                                values="roi_percent", aggfunc="mean")
        sns.heatmap(pivot, annot=True, fmt=".1f", cmap="YlOrRd", ax=ax,
                    linewidths=1, cbar_kws={"label": "Mean ROI (%)"},
                    annot_kws={"size": 13, "weight": "bold"})
        ax.set_title("Mean ROI — AI-Enabled × Cloud", fontweight="bold")
        ax.set_xticklabels(["No Cloud", "Cloud"])
        ax.set_yticklabels(["No AI", "AI"], rotation=0)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

# ── Tab 2: Model performance ───────────────────────────────────────────────────
with tab2:
    st.markdown('<div class="section">Gradient Boosting — Test Set Performance</div>', unsafe_allow_html=True)
    m1, m2, m3 = st.columns(3)
    for col, label, val, good_dir in [
        (m1, "R² Score",  f"{metrics['R2']:.3f}",  "high"),
        (m2, "MAE (%)",   f"{metrics['MAE']:.2f}",  "low"),
        (m3, "RMSE (%)",  f"{metrics['RMSE']:.2f}", "low"),
    ]:
        col.metric(label, val)

    fig = plot_actual_vs_predicted(metrics["y_test"], metrics["y_pred"], "Gradient Boosting")
    st.pyplot(fig); plt.close()

# ── Tab 3: Feature importance ──────────────────────────────────────────────────
with tab3:
    st.markdown('<div class="section">Top Features Driving ROI Prediction</div>', unsafe_allow_html=True)
    top_n = st.slider("Show top N features", 10, 40, 20)
    fig = plot_feature_importance(imp_df, top_n=top_n)
    st.pyplot(fig); plt.close()

    st.markdown("**Top 10 Features Table**")
    st.dataframe(imp_df.head(10).style.bar(
        subset=["importance"], color="#1565C0"
    ), use_container_width=True)

# ── Tab 4: Project Explorer ────────────────────────────────────────────────────
with tab4:
    st.markdown('<div class="section">Filtered Project Explorer</div>', unsafe_allow_html=True)
    show_cols = ["project_id","project_name","project_status","automation_type",
                 "industry","country","budget_usd","annual_savings_usd","roi_percent",
                 "robots_deployed","ai_enabled","cloud_deployment"]
    st.dataframe(
        dff[show_cols].sort_values("roi_percent", ascending=False)
            .reset_index(drop=True)
            .style.background_gradient(subset=["roi_percent"], cmap="RdYlGn"),
        height=460,
        use_container_width=True,
    )
    csv = dff[show_cols].to_csv(index=False)
    st.download_button("⬇️ Download filtered data", csv, "filtered_projects.csv", "text/csv")

# ── Footer ─────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption("📌 **Model:** Gradient Boosting Regressor | **Features:** 12 engineered + OHE categoricals | "
           "**Training set:** 80% of Completed/Planned projects | "
           "**Target:** `roi_percent` (range 15–500%)")
