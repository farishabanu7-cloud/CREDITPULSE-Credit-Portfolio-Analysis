import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# ============================================================
# CREDITPULSE | Credit Portfolio Segmentation & Risk Intelligence
# ============================================================

st.set_page_config(
    page_title="CREDITPULSE | Risk Intelligence",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_DIR = Path(__file__).parent / "dashboard_data"
PORTFOLIO_FILE = DATA_DIR / "credit_portfolio_dashboard_data.csv.gz"
PROFILE_FILE = DATA_DIR / "full_cluster_risk_profile.csv"
MODEL_FILE = DATA_DIR / "model_comparison.csv"

# ------------------------- THEME -----------------------------
st.markdown("""
<style>
/* Remove Streamlit's white top toolbar and reclaim vertical space */
[data-testid="stHeader"] {display:none;}
[data-testid="stToolbar"] {display:none;}
[data-testid="stDecoration"] {display:none;}
.block-container {padding-top:1.15rem !important; padding-bottom:1.1rem !important; max-width:100%;}
section.main > div {padding-top:0 !important;}
.stApp {background: linear-gradient(135deg,#071421,#0B1F32); color:#EAF2F8;}
[data-testid="stSidebar"] {background:linear-gradient(180deg,#0D263B,#071421); border-right:1px solid #1D4055;}
[data-testid="stSidebar"] * {color:#EAF2F8;}
h1,h2,h3,h4 {color:#F2F7FA; margin-top:.35rem !important; margin-bottom:.45rem !important;}
p,label {color:#B8CAD8;}
div[data-testid="stMetric"] {
  background:#102A3D; border:1px solid #1D455B; padding:12px 14px;
  border-radius:12px; min-height:106px; overflow:visible;
}
div[data-testid="stMetricLabel"] {color:#9CB6C7; white-space:normal !important; font-size:.88rem;}
div[data-testid="stMetricValue"] {
  color:#45D6BC; font-size:clamp(1.15rem, 1.65vw, 1.8rem) !important;
  line-height:1.2; white-space:normal !important; overflow-wrap:anywhere;
}
div[data-testid="stMetricDelta"] {font-size:.8rem;}
hr {border-color:#23465B; margin:.65rem 0 !important;}
[data-testid="stVerticalBlock"] {gap:.65rem;}
[data-testid="stPlotlyChart"] {margin-top:-.25rem;}
[data-testid="stCaptionContainer"] {margin-top:.1rem;}
</style>
""", unsafe_allow_html=True)

PLOT_LAYOUT = dict(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font_color="#EAF2F8",
    margin=dict(t=24, b=18, l=12, r=12),
)

# ---------------------- LOAD DATA ----------------------------
@st.cache_data
def load_data():
    if not PORTFOLIO_FILE.exists():
        raise FileNotFoundError(
            f"Missing {PORTFOLIO_FILE.name}. Run the dashboard export cells "
            "at the end of Credit_Portfolio_Analysis.ipynb first."
        )
    portfolio = pd.read_csv(PORTFOLIO_FILE)
    profile = pd.read_csv(PROFILE_FILE, index_col=0) if PROFILE_FILE.exists() else pd.DataFrame()
    models = pd.read_csv(MODEL_FILE) if MODEL_FILE.exists() else pd.DataFrame()
    return portfolio, profile, models

try:
    df, cluster_profile, model_comparison = load_data()
except Exception as exc:
    st.title("🏦 CREDITPULSE")
    st.error(f"Dashboard data could not be loaded: {exc}")
    st.markdown("""
    **Required folder structure**
    ```text
    project/
    ├── app.py
    └── dashboard_data/
        ├── credit_portfolio_dashboard_data.csv.gz
        ├── full_cluster_risk_profile.csv
        └── model_comparison.csv
    ```
    In your notebook, run the final **Export CREDITPULSE dashboard data** cell.
    Then place the generated `dashboard_data` folder beside `app.py`.
    """)
    st.stop()

required = {"Default", "Cluster", "loan_amnt", "fico_n", "dti_n"}
missing = required - set(df.columns)
if missing:
    st.error(f"Portfolio file is missing required columns: {', '.join(sorted(missing))}")
    st.stop()

df["Cluster"] = df["Cluster"].astype(str)
df["Default"] = pd.to_numeric(df["Default"], errors="coerce")
for col in ["loan_amnt", "fico_n", "dti_n", "revenue"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

# ---------------------- SIDEBAR ------------------------------
with st.sidebar:
    st.markdown("# 🏦 CREDITPULSE")
    st.caption("CREDIT PORTFOLIO INTELLIGENCE")
    st.markdown("---")
    page = st.radio(
        "DASHBOARD NAVIGATION",
        [
            "Executive Overview",
            "Borrower Segmentation",
            "Credit Risk Intelligence",
            "Model Performance",
            "Business Insights",
            "Data & Methodology",
        ],
    )
    st.markdown("---")
    st.caption("Credit Risk Analytics Platform")
    st.caption("Machine Learning Project")

st.markdown("<h1 style='color:#45D6BC;'>CREDITPULSE</h1>", unsafe_allow_html=True)
st.markdown("### Credit Portfolio Segmentation & Risk Intelligence")
st.markdown(
    "<p style='color:#91AFC2;'>Data-driven borrower segmentation and historical credit risk analysis</p>",
    unsafe_allow_html=True,
)
st.markdown("---")

# ---------------------- GLOBAL FILTERS -----------------------
with st.sidebar:
    st.markdown("### Portfolio Filters")
    cluster_options = sorted(df["Cluster"].dropna().unique().tolist())
    selected_clusters = st.multiselect(
        "Borrower cluster", cluster_options, default=cluster_options
    )
    default_filter = st.selectbox(
        "Historical default status",
        ["All borrowers", "Defaulted", "Non-defaulted"],
    )

filtered = df[df["Cluster"].isin(selected_clusters)].copy()
if default_filter == "Defaulted":
    filtered = filtered[filtered["Default"] == 1]
elif default_filter == "Non-defaulted":
    filtered = filtered[filtered["Default"] == 0]

if filtered.empty:
    st.warning("No borrowers match the selected filters. Change the filters in the sidebar.")
    st.stop()

# ---------------------- HELPERS ------------------------------
def money(value):
    return f"${value:,.0f}" if pd.notna(value) else "N/A"

def style_fig(fig, height=330):
    fig.update_layout(**PLOT_LAYOUT, height=height)
    return fig

def show_kpis(data):
    borrowers = len(data)
    defaults = int(data["Default"].fillna(0).sum())
    default_rate = data["Default"].mean() * 100
    loan_avg = data["loan_amnt"].mean()
    fico_avg = data["fico_n"].mean()
    dti_avg = data["dti_n"].mean()
    c1,c2,c3,c4,c5 = st.columns(5)
    c1.metric("Total Borrowers", f"{borrowers:,.0f}")
    c2.metric("Historical Defaults", f"{defaults:,.0f}")
    c3.metric("Historical Default Rate", f"{default_rate:.2f}%")
    c4.metric("Average FICO Score", f"{fico_avg:,.1f}")
    c5.metric("Average Loan Amount", money(loan_avg))
    return default_rate

# ---------------------- PAGE 1 -------------------------------
if page == "Executive Overview":
    st.subheader("Executive Overview")
    overall_rate = show_kpis(filtered)
    st.caption("All figures below reflect the active sidebar filters.")
    left, right = st.columns([1, 1], gap="medium")

    with left:
        st.markdown("#### Borrower distribution by cluster")
        counts = filtered["Cluster"].value_counts().sort_index().rename_axis("Cluster").reset_index(name="Borrowers")
        counts["Cluster label"] = counts["Cluster"].map(lambda value: f"Cluster {value}")
        fig = px.pie(
            counts, names="Cluster label", values="Borrowers", hole=.60,
            color_discrete_sequence=["#45D6BC","#3185A8","#F5B942","#8B78D6","#E17B70"]
        )
        fig.update_traces(
            textposition="inside", textinfo="label+percent",
            insidetextorientation="horizontal",
            hovertemplate="%{label}<br>Borrowers: %{value:,}<br>Share: %{percent}<extra></extra>"
        )
        fig.update_layout(
            showlegend=False, uniformtext_minsize=11, uniformtext_mode="hide",
            margin=dict(t=12, b=12, l=8, r=8), height=335
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    with right:
        st.markdown("#### Historical default rate by cluster")
        risk = filtered.groupby("Cluster").agg(
            Borrowers=("Default","count"), Default_Rate=("Default", lambda x: x.mean()*100)
        ).reset_index()
        risk["Cluster label"] = risk["Cluster"].map(lambda value: f"Cluster {value}")
        fig = px.bar(
            risk, x="Cluster label", y="Default_Rate", color="Default_Rate",
            color_continuous_scale=["#45D6BC","#F5B942","#E45D65"],
            text="Default_Rate", custom_data=["Borrowers"]
        )
        fig.update_traces(
            texttemplate="%{text:.1f}%", textposition="outside", cliponaxis=False,
            hovertemplate="%{x}<br>Historical default rate: %{y:.2f}%<br>Borrowers: %{customdata[0]:,}<extra></extra>"
        )
        fig.add_hline(
            y=overall_rate, line_dash="dash", line_color="#F5B942", line_width=1.5,
            annotation_text=f"Portfolio avg. {overall_rate:.1f}%",
            annotation_position="top left",
            annotation_font_size=10
        )
        fig.update_layout(
            coloraxis_showscale=False, yaxis_title="Historical default rate (%)",
            xaxis_title="", yaxis_range=[0, min(100, max(30, risk["Default_Rate"].max()*1.22))],
            margin=dict(t=28, b=12, l=12, r=12), height=335,
            bargap=.35
        )
        st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    st.markdown("#### Portfolio snapshot")
    a,b,c = st.columns(3)
    a.metric("Total loan exposure", money(filtered["loan_amnt"].sum()))
    b.metric("Average DTI", f"{filtered['dti_n'].mean():.2f}")
    c.metric("Borrower segments", f"{filtered['Cluster'].nunique()}")
    st.info("This page summarizes historical portfolio patterns. It does not generate an individual borrower's probability of default.")

# ---------------------- PAGE 2 -------------------------------
elif page == "Borrower Segmentation":
    st.subheader("Borrower Segmentation")
    show_kpis(filtered)
    profile = filtered.groupby("Cluster").agg(
        Borrowers=("Default","size"),
        Default_Count=("Default","sum"),
        Default_Rate=("Default", lambda x: x.mean()*100),
        Average_Revenue=("revenue","mean") if "revenue" in filtered else ("loan_amnt","mean"),
        Average_DTI=("dti_n","mean"),
        Average_Loan_Amount=("loan_amnt","mean"),
        Average_FICO=("fico_n","mean"),
    ).reset_index()
    col1,col2 = st.columns(2)
    with col1:
        fig = px.bar(profile, x="Cluster", y="Borrowers", text="Borrowers", color="Cluster")
        fig.update_layout(showlegend=False, yaxis_title="Borrower count")
        st.plotly_chart(style_fig(fig), use_container_width=True, config={"displayModeBar": False})
    with col2:
        fig = px.bar(profile, x="Cluster", y="Default_Rate", text="Default_Rate", color="Default_Rate",
                     color_continuous_scale=["#45D6BC","#F5B942","#E45D65"])
        fig.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        fig.update_layout(coloraxis_showscale=False, yaxis_title="Historical default rate (%)")
        st.plotly_chart(style_fig(fig), use_container_width=True, config={"displayModeBar": False})
    st.markdown("#### Financial characteristics by cluster")
    metric = st.selectbox("Compare cluster characteristic",
                          ["Average_DTI","Average_Loan_Amount","Average_FICO"] +
                          (["Average_Revenue"] if "revenue" in filtered else []))
    fig = px.bar(profile, x="Cluster", y=metric, color="Cluster", text_auto=".2f")
    fig.update_layout(showlegend=False, yaxis_title=metric.replace("_"," "))
    st.plotly_chart(style_fig(fig), use_container_width=True, config={"displayModeBar": False})
    st.markdown("#### Cluster profile table")
    st.dataframe(profile.round(2), use_container_width=True, hide_index=True)

# ---------------------- PAGE 3 -------------------------------
elif page == "Credit Risk Intelligence":
    st.subheader("Credit Risk Intelligence")
    show_kpis(filtered)
    risk = filtered.groupby("Cluster").agg(
        Borrowers=("Default","size"),
        Defaults=("Default","sum"),
        Default_Rate=("Default",lambda x:x.mean()*100),
        Average_FICO=("fico_n","mean"),
        Average_DTI=("dti_n","mean"),
        Average_Loan=("loan_amnt","mean"),
    ).reset_index()
    left,right = st.columns(2)
    with left:
        fig = px.scatter(risk, x="Average_DTI", y="Default_Rate", size="Borrowers",
                         color="Cluster", hover_data=["Average_FICO","Average_Loan"])
        fig.update_layout(xaxis_title="Average debt-to-income ratio", yaxis_title="Historical default rate (%)")
        st.plotly_chart(style_fig(fig), use_container_width=True, config={"displayModeBar": False})
    with right:
        fig = px.bar(risk, x="Cluster", y="Defaults", color="Default_Rate",
                     color_continuous_scale=["#45D6BC","#F5B942","#E45D65"], text="Defaults")
        fig.update_layout(coloraxis_showscale=False, yaxis_title="Historical default count")
        st.plotly_chart(style_fig(fig), use_container_width=True, config={"displayModeBar": False})
    st.markdown("#### Risk profile details")
    st.dataframe(risk.round(2), use_container_width=True, hide_index=True)
    st.caption("Default rate is calculated from the historical Default label in the dataset. It is descriptive, not a forward-looking risk score.")

# ---------------------- PAGE 4 -------------------------------
elif page == "Model Performance":
    st.subheader("Clustering Model Performance")
    if model_comparison.empty:
        st.warning("model_comparison.csv is not available in dashboard_data.")
    else:
        score_col = "Silhouette Score"
        if score_col not in model_comparison.columns:
            st.error(f"Expected '{score_col}' column in model_comparison.csv.")
        else:
            fig = px.bar(model_comparison, x="Algorithm", y=score_col, text=score_col,
                         color="Algorithm")
            fig.update_traces(texttemplate="%{text:.4f}", textposition="outside")
            fig.update_layout(yaxis_title="Silhouette score", showlegend=False)
            st.plotly_chart(style_fig(fig), use_container_width=True, config={"displayModeBar": False})
            st.dataframe(model_comparison.round(4), use_container_width=True, hide_index=True)
            st.markdown("""
            **How to read this:** the silhouette score measures how separated and compact
            the clusters are. A higher score is generally better, but it should be interpreted
            alongside cluster sizes and business usefulness.
            """)
    st.warning("The notebook's exported model comparison contains clustering evaluation scores, not supervised default-prediction accuracy.")

# ---------------------- PAGE 5 -------------------------------
elif page == "Business Insights":
    st.subheader("Business Insights & Actions")
    overall_rate = filtered["Default"].mean()*100
    risk = filtered.groupby("Cluster").agg(
        Borrowers=("Default","size"),
        Default_Rate=("Default",lambda x:x.mean()*100),
        Average_DTI=("dti_n","mean"),
        Average_Loan=("loan_amnt","mean"),
        Average_FICO=("fico_n","mean"),
    ).reset_index()
    risk["Difference from portfolio average (pp)"] = risk["Default_Rate"] - overall_rate
    st.markdown(f"Portfolio historical default rate under current filters: **{overall_rate:.2f}%**")
    for _, row in risk.sort_values("Default_Rate", ascending=False).iterrows():
        direction = "above" if row["Default_Rate"] > overall_rate else "at or below"
        st.markdown(
            f"**Cluster {row['Cluster']}** — {int(row['Borrowers']):,} borrowers; "
            f"default rate {row['Default_Rate']:.2f}% ({direction} the filtered portfolio average); "
            f"average DTI {row['Average_DTI']:.2f}; average loan {money(row['Average_Loan'])}; "
            f"average FICO {row['Average_FICO']:.1f}."
        )
    st.markdown("#### Recommendations from the notebook")
    st.markdown("""
    - **Cluster 0 – Stronger Credit Profile:** maintain regular monitoring while considering this segment for suitable lending opportunities.
    - **Cluster 1 – Higher Credit Risk:** apply more detailed affordability assessments, focusing on debt-to-income ratios and repayment capacity.
    - **Cluster 2 – Larger Loan Exposure:** carefully assess loan affordability and exposure because this segment has relatively large average loan amounts.
    - **Cluster 3 – Stable Historical Segment:** continue monitoring this segment and consider its relatively low historical default rate during portfolio planning.
    - **Cluster 4 – Lower-Income Segment:** evaluate income stability and repayment affordability before approving additional credit exposure.
    """)
    st.caption("These cluster labels and recommendations are exploratory historical interpretations from the notebook. Validate them against the current exported profile before operational use.")

# ---------------------- PAGE 6 -------------------------------
elif page == "Data & Methodology":
    st.subheader("Data & Methodology")
    st.markdown("""
    **Project objective:** identify groups of borrowers with similar financial characteristics,
    understand their historical credit-risk patterns, and discover meaningful portfolio segments.

    **Notebook workflow**
    1. Business understanding and data loading
    2. Data quality assessment and cleaning
    3. Exploratory data analysis
    4. Feature engineering, encoding and scaling
    5. Dimensionality reduction using Incremental PCA
    6. Clustering with K-Means, Agglomerative Hierarchical Clustering and DBSCAN
    7. Cluster evaluation and risk profiling
    8. Anomaly exploration using Isolation Forest
    9. Additional visual exploration using t-SNE and UMAP
    10. Exporting portfolio, cluster profile and model comparison data

    **Dataset notes from the notebook:** 1,347,681 records and 15 original columns; no duplicate records
    were identified; `desc` was removed because it had approximately 91.16% missing values;
    the historical default class represented approximately 19.98% of records.

    **Important distinction:** this is an unsupervised borrower segmentation project.
    The notebook uses the historical `Default` field to profile clusters after clustering;
    it does not train a supervised model that predicts an individual borrower's future default.
    """)
    st.markdown("#### Available exported fields")
    st.write(", ".join(df.columns.tolist()))
    st.markdown("#### Current filtered sample")
    st.dataframe(filtered.head(100), use_container_width=True)

st.markdown("---")
st.caption("CREDITPULSE | Historical portfolio analysis • Use model outputs as decision support, not automatic lending rules.")
