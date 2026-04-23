import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, ConfusionMatrixDisplay
from sklearn.cluster import KMeans
import pickle
import os
import io

# ─────────────────────────── Page config ───────────────────────────
st.set_page_config(
    page_title="India MPI Dashboard",
    page_icon="🇮🇳",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────── Custom CSS ───────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;600;700&family=JetBrains+Mono:wght@400;600&display=swap');

html, body, [class*="css"] { font-family: 'Sora', sans-serif; }

.block-container { padding-top: 2rem; padding-bottom: 2rem; }

.metric-card {
    background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    border: 1px solid #0f3460;
    border-radius: 12px;
    padding: 1.2rem 1.5rem;
    text-align: center;
    color: white;
}
.metric-card .label { font-size: 0.75rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 4px; }
.metric-card .value { font-size: 1.8rem; font-weight: 700; font-family: 'JetBrains Mono', monospace; color: #e2e8f0; }
.metric-card .delta { font-size: 0.8rem; margin-top: 4px; }

.section-header {
    background: linear-gradient(90deg, #e74c3c, #f39c12);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 1.3rem;
    font-weight: 700;
    margin-bottom: 0.5rem;
}

.insight-box {
    background: #0f172a;
    border-left: 4px solid #e74c3c;
    border-radius: 6px;
    padding: 1rem 1.2rem;
    margin: 1rem 0;
    color: #cbd5e1;
    font-size: 0.88rem;
    line-height: 1.6;
}

div[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0f172a 0%, #1e293b 100%);
}
div[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
div[data-testid="stSidebar"] .stSelectbox label { color: #94a3b8 !important; }

h1 { font-family: 'Sora', sans-serif !important; font-weight: 700 !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────── Helpers ───────────────────────────
PLT_DARK = {
    "figure.facecolor": "#0f172a",
    "axes.facecolor":   "#1e293b",
    "axes.edgecolor":   "#334155",
    "axes.labelcolor":  "#e2e8f0",
    "xtick.color":      "#94a3b8",
    "ytick.color":      "#94a3b8",
    "text.color":       "#e2e8f0",
    "grid.color":       "#1e3a5f",
    "grid.alpha":       0.5,
    "legend.facecolor": "#1e293b",
    "legend.edgecolor": "#334155",
}

def apply_dark():
    plt.rcParams.update(PLT_DARK)

def fig_to_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=150, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    buf.seek(0)
    return buf

# ─────────────────────────── Data loading ───────────────────────────
@st.cache_data
def load_data(uploaded_file):
    xl = pd.ExcelFile(uploaded_file)
    mpi = xl.parse("NITI_MPI_States")
    shdi = xl.parse("GDL_SHDI_States")
    mpi = mpi.rename(columns={
        "headcount_2019_21_pct": "headcount_2019_21",
        "headcount_2015_16_pct": "headcount_2015_16",
        "change_pct_points":     "change_pct",
    })
    return mpi, shdi

@st.cache_data
def build_merged(mpi_df, shdi_df):
    shdi_states = shdi_df[shdi_df["state_ut"] != "Total"].copy()
    merged = pd.merge(
        mpi_df[["state_ut", "headcount_2019_21", "headcount_2015_16", "change_pct"]],
        shdi_states[["state_ut", "2019", "2020", "2021", "2022", "2023"]].rename(
            columns={"2019": "hdi_2019", "2020": "hdi_2020",
                     "2021": "hdi_2021", "2022": "hdi_2022", "2023": "hdi_2023"}),
        on="state_ut", how="inner",
    )
    return merged, shdi_states

@st.cache_data
def run_ml(merged_df):
    df = merged_df.copy()
    median_pov = df["headcount_2019_21"].median()
    df["high_poverty"] = (df["headcount_2019_21"] > median_pov).astype(int)

    features = ["hdi_2019", "hdi_2023", "change_pct"]
    X = df[features].values
    y = df["high_poverty"].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.25, random_state=42, stratify=y)
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train, y_train)
    y_pred = lr.predict(X_test)
    y_prob = lr.predict_proba(X_test)[:, 1]
    report = classification_report(y_test, y_pred,
                                   target_names=["Low Poverty", "High Poverty"],
                                   output_dict=True)
    auc = roc_auc_score(y_test, y_prob)

    kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
    df["Cluster"] = kmeans.fit_predict(X_scaled)
    cluster_summary = df.groupby("Cluster")[
        ["headcount_2019_21", "change_pct", "hdi_2019", "hdi_2023"]].mean().round(3)

    risk_map = cluster_summary["headcount_2019_21"].rank().astype(int).to_dict()
    label_map = {k: ["Low Risk", "Medium Risk", "High Risk"][v - 1] for k, v in risk_map.items()}
    df["RiskSegment"] = df["Cluster"].map(label_map)

    # TOPSIS
    topsis_df = df[["hdi_2023", "headcount_2019_21", "change_pct"]].copy()
    matrix = topsis_df.values.astype(float)
    norm = matrix / np.sqrt((matrix ** 2).sum(axis=0))
    weights = np.array([0.40, 0.35, 0.25])
    weighted = norm * weights
    benefit = [True, False, False]
    ideal_best  = np.where(benefit, weighted.max(0), weighted.min(0))
    ideal_worst = np.where(benefit, weighted.min(0), weighted.max(0))
    d_best  = np.sqrt(((weighted - ideal_best) ** 2).sum(axis=1))
    d_worst = np.sqrt(((weighted - ideal_worst) ** 2).sum(axis=1))
    df["TOPSIS_Score"] = d_worst / (d_best + d_worst)

    return df, lr, scaler, kmeans, X_test, y_test, report, auc, cluster_summary, median_pov

# ─────────────────────────── Sidebar ───────────────────────────
with st.sidebar:
    st.markdown("## 🇮🇳 India MPI\n**State-Level Analysis**")
    st.markdown("---")
    uploaded = st.file_uploader(
        "Upload `mpi_project_data_sources.xlsx`",
        type=["xlsx"],
        help="Must contain sheets: NITI_MPI_States and GDL_SHDI_States",
    )
    st.markdown("---")
    st.markdown("**Navigate**")
    section = st.radio("", [
        "📊 Overview",
        "📉 Poverty Distribution",
        "🔝 State Rankings",
        "📈 HDI Trends",
        "🔗 MPI vs HDI",
        "🤖 ML Models",
        "🏆 TOPSIS Ranking",
        "📋 Key Findings",
    ], label_visibility="collapsed")
    st.markdown("---")
    st.markdown(
        "<small style='color:#475569'>Data: NITI Aayog MPI 2023<br>Global Data Lab SHDI</small>",
        unsafe_allow_html=True,
    )

# ─────────────────────────── Main ───────────────────────────
st.markdown("# 🇮🇳 India Multidimensional Poverty Index")
st.markdown("#### State-Level Analysis Dashboard — NITI Aayog MPI × Subnational HDI")

if uploaded is None:
    st.info("👈 Upload your Excel file from the sidebar to begin.")
    st.markdown("""
    **What this dashboard covers:**
    - Poverty headcount distribution & state rankings
    - Poverty reduction progress (2015-16 → 2019-21)
    - Subnational HDI trends (2019–2023)
    - MPI vs HDI correlation analysis
    - Logistic Regression & K-Means ML models
    - TOPSIS multi-criteria development ranking
    """)
    st.stop()

mpi, shdi = load_data(uploaded)
merged, shdi_states = build_merged(mpi, shdi)
model_df, lr_model, scaler, kmeans, X_test, y_test, report, auc, cluster_summary, median_pov = run_ml(merged)

apply_dark()

# ══════════════════════════════════════════════════════════════
# SECTION: OVERVIEW
# ══════════════════════════════════════════════════════════════
if section == "📊 Overview":
    c1, c2, c3, c4 = st.columns(4)
    avg_pov = mpi["headcount_2019_21"].mean()
    best_state = mpi.loc[mpi["change_pct"].idxmin(), "state_ut"]
    best_val   = mpi["change_pct"].min()
    high_count = (mpi["headcount_2019_21"] > 30).sum()
    corr       = merged["hdi_2019"].corr(merged["headcount_2019_21"])

    for col, label, value, delta in zip(
        [c1, c2, c3, c4],
        ["Avg Poverty Rate", "States > 30% Poverty", "HDI–MPI Correlation", "Best Reducer"],
        [f"{avg_pov:.1f}%", str(high_count), f"{corr:.3f}", best_state],
        ["2019–21 headcount", "High-burden states", "Strong negative", f"{best_val:.1f} pp"],
    ):
        col.markdown(f"""
        <div class="metric-card">
          <div class="label">{label}</div>
          <div class="value">{value}</div>
          <div class="delta" style="color:#94a3b8">{delta}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Poverty category bar
    bins   = [0, 5, 15, 30, 100]
    labels = ["Very Low (<5%)", "Low (5–15%)", "Moderate (15–30%)", "High (>30%)"]
    mpi["poverty_category"] = pd.cut(mpi["headcount_2019_21"], bins=bins, labels=labels)

    fig, ax = plt.subplots(figsize=(8, 4))
    counts = mpi["poverty_category"].value_counts()[labels]
    colors = ["#2ecc71", "#f1c40f", "#e67e22", "#e74c3c"]
    bars = ax.bar(labels, counts, color=colors, edgecolor="#0f172a", linewidth=0.8)
    ax.set_title("States/UTs by Poverty Category (2019-21 MPI Headcount)", fontsize=13, pad=12)
    ax.set_ylabel("Number of States/UTs")
    ax.set_ylim(0, counts.max() + 3)
    for bar in bars:
        ax.annotate(str(int(bar.get_height())),
                    (bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.2),
                    ha="center", fontsize=11, fontweight="bold")
    plt.xticks(rotation=12)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    st.markdown(f"""<div class="insight-box">
    📌 <b>National average poverty rate (2019-21):</b> {avg_pov:.2f}%<br>
    {high_count} states/UTs still have poverty headcount above 30%, mainly concentrated in Central and Eastern India.
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# SECTION: POVERTY DISTRIBUTION
# ══════════════════════════════════════════════════════════════
elif section == "📉 Poverty Distribution":
    st.markdown('<div class="section-header">Distribution of Poverty Headcount — 2015-16 vs 2019-21</div>', unsafe_allow_html=True)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    sns.histplot(mpi["headcount_2015_16"], color="#e74c3c", kde=True, alpha=0.55, label="2015-16", bins=15, ax=ax)
    sns.histplot(mpi["headcount_2019_21"], color="#2ecc71", kde=True, alpha=0.55, label="2019-21", bins=15, ax=ax)
    ax.set_title("Distribution of State-level Poverty Headcount Rates", fontsize=13)
    ax.set_xlabel("Poverty Headcount (%)")
    ax.set_ylabel("Count")
    ax.legend()
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    col1, col2 = st.columns(2)
    col1.metric("Mean 2015-16", f"{mpi['headcount_2015_16'].mean():.2f}%")
    col1.metric("Median 2015-16", f"{mpi['headcount_2015_16'].median():.2f}%")
    col2.metric("Mean 2019-21", f"{mpi['headcount_2019_21'].mean():.2f}%",
                delta=f"{mpi['headcount_2019_21'].mean() - mpi['headcount_2015_16'].mean():.2f}%")
    col2.metric("Median 2019-21", f"{mpi['headcount_2019_21'].median():.2f}%",
                delta=f"{mpi['headcount_2019_21'].median() - mpi['headcount_2015_16'].median():.2f}%")


# ══════════════════════════════════════════════════════════════
# SECTION: STATE RANKINGS
# ══════════════════════════════════════════════════════════════
elif section == "🔝 State Rankings":
    tab1, tab2 = st.tabs(["Top/Bottom States (2019-21)", "Poverty Reduction"])

    with tab1:
        fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
        top10 = mpi.nlargest(10, "headcount_2019_21").sort_values("headcount_2019_21")
        bot10 = mpi.nsmallest(10, "headcount_2019_21").sort_values("headcount_2019_21", ascending=False)

        axes[0].barh(top10["state_ut"], top10["headcount_2019_21"], color="#e74c3c", edgecolor="#0f172a")
        axes[0].set_title("🔴 Highest MPI Headcount (2019-21)", fontsize=12)
        axes[0].set_xlabel("Poverty Headcount (%)")

        axes[1].barh(bot10["state_ut"], bot10["headcount_2019_21"], color="#2ecc71", edgecolor="#0f172a")
        axes[1].set_title("🟢 Lowest MPI Headcount (2019-21)", fontsize=12)
        axes[1].set_xlabel("Poverty Headcount (%)")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

    with tab2:
        mpi_sorted = mpi.sort_values("change_pct")
        colors = ["#e74c3c" if x < -10 else "#f39c12" if x < -5 else "#2ecc71"
                  for x in mpi_sorted["change_pct"]]

        fig, ax = plt.subplots(figsize=(12, 7))
        ax.barh(mpi_sorted["state_ut"], mpi_sorted["change_pct"],
                color=colors, edgecolor="#0f172a", height=0.7)
        ax.axvline(0, color="#e2e8f0", linewidth=0.8)
        ax.set_title("Change in MPI Headcount: 2015-16 → 2019-21\n(Negative = Improvement)", fontsize=13)
        ax.set_xlabel("Change (Percentage Points)")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        best  = mpi.loc[mpi["change_pct"].idxmin()]
        worst = mpi.loc[mpi["change_pct"].idxmax()]
        st.success(f"🏆 Best performer: **{best['state_ut']}** ({best['change_pct']:.2f} pp)")
        st.warning(f"⚠️ Worst performer: **{worst['state_ut']}** (+{worst['change_pct']:.2f} pp)")


# ══════════════════════════════════════════════════════════════
# SECTION: HDI TRENDS
# ══════════════════════════════════════════════════════════════
elif section == "📈 HDI Trends":
    st.markdown('<div class="section-header">Subnational HDI Trends (2019–2023)</div>', unsafe_allow_html=True)

    all_states = sorted(shdi_states["state_ut"].unique().tolist())
    default = ["Bihar", "Kerala", "Uttar Pradesh", "Tamil Nadu", "Jharkhand", "Goa"]
    default = [s for s in default if s in all_states]
    selected = st.multiselect("Select states to compare:", all_states, default=default)

    if selected:
        hdi_cols = ["2019", "2020", "2021", "2022", "2023"]
        palette  = sns.color_palette("tab10", len(selected))
        fig, ax  = plt.subplots(figsize=(10, 5))
        for i, state in enumerate(selected):
            row = shdi_states[shdi_states["state_ut"] == state]
            if not row.empty:
                ax.plot(hdi_cols, row[hdi_cols].values[0],
                        marker="o", label=state, color=palette[i], linewidth=2)
        ax.set_title("Subnational HDI Trends (2019–2023)", fontsize=13)
        ax.set_xlabel("Year"); ax.set_ylabel("SHDI Value")
        ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()


# ══════════════════════════════════════════════════════════════
# SECTION: MPI vs HDI
# ══════════════════════════════════════════════════════════════
elif section == "🔗 MPI vs HDI":
    st.markdown('<div class="section-header">Correlation: MPI Headcount vs HDI (2019)</div>', unsafe_allow_html=True)

    fig, ax = plt.subplots(figsize=(10, 5.5))
    scatter = ax.scatter(merged["hdi_2019"], merged["headcount_2019_21"],
                         c=merged["headcount_2019_21"], cmap="RdYlGn_r",
                         s=merged["headcount_2019_21"] * 6 + 30, alpha=0.85, edgecolors="#0f172a", linewidth=0.5)
    for _, row in merged.iterrows():
        ax.annotate(row["state_ut"],
                    (row["hdi_2019"], row["headcount_2019_21"]),
                    fontsize=6, ha="left", va="bottom", color="#94a3b8")
    plt.colorbar(scatter, ax=ax, label="MPI Headcount (%)")
    ax.set_title("MPI Headcount (2019-21) vs Subnational HDI (2019)", fontsize=13)
    ax.set_xlabel("HDI 2019"); ax.set_ylabel("MPI Headcount (%)")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    corr = merged["hdi_2019"].corr(merged["headcount_2019_21"])
    st.metric("Pearson Correlation (HDI vs MPI Headcount)", f"{corr:.3f}")
    st.markdown(f"""<div class="insight-box">
    A strong negative correlation of <b>{corr:.3f}</b> confirms that higher HDI is strongly associated with lower poverty rates.
    States like Kerala and Goa cluster at high HDI / low poverty, while Bihar and Jharkhand occupy the opposite end.
    </div>""", unsafe_allow_html=True)

    # Heatmap
    st.markdown("#### Correlation Heatmap")
    num_df = model_df[["headcount_2019_21", "change_pct", "hdi_2019", "hdi_2023"]].copy()
    num_df.columns = ["MPI_2019_21", "MPI_Change", "HDI_2019", "HDI_2023"]
    mask = np.triu(np.ones_like(num_df.corr(), dtype=bool))
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(num_df.corr(), annot=True, fmt=".2f", cmap="RdYlGn",
                mask=mask, linewidths=0.5, vmin=-1, vmax=1, ax=ax)
    ax.set_title("Correlation Heatmap — MPI & HDI Indicators")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


# ══════════════════════════════════════════════════════════════
# SECTION: ML MODELS
# ══════════════════════════════════════════════════════════════
elif section == "🤖 ML Models":
    tab1, tab2 = st.tabs(["Logistic Regression", "K-Means Clustering"])

    with tab1:
        st.markdown('<div class="section-header">High vs Low Poverty Classification</div>', unsafe_allow_html=True)
        col1, col2, col3 = st.columns(3)
        col1.metric("AUC-ROC", f"{auc:.4f}")
        col2.metric("Precision (High Poverty)", f"{report['High Poverty']['precision']:.2f}")
        col3.metric("Recall (High Poverty)",    f"{report['High Poverty']['recall']:.2f}")

        st.markdown(f"""<div class="insight-box">
        Median poverty threshold: <b>{median_pov:.2f}%</b><br>
        Features used: HDI 2019, HDI 2023, Change in MPI headcount
        </div>""", unsafe_allow_html=True)

        fig, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay.from_estimator(
            lr_model, X_test, y_test,
            display_labels=["Low Poverty", "High Poverty"],
            cmap="Blues", ax=ax)
        ax.set_title("Confusion Matrix — Logistic Regression")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        st.markdown("#### Classification Report")
        rdf = pd.DataFrame(report).T.round(3)
        st.dataframe(rdf.style.background_gradient(cmap="RdYlGn", subset=["precision", "recall", "f1-score"]))

    with tab2:
        st.markdown('<div class="section-header">K-Means State Development Segments</div>', unsafe_allow_html=True)

        colors_k = ["#2ecc71", "#f39c12", "#e74c3c"]
        fig, ax = plt.subplots(figsize=(9, 5.5))
        for i in range(3):
            sub = model_df[model_df["Cluster"] == i]
            ax.scatter(sub["hdi_2019"], sub["headcount_2019_21"],
                       label=f"Cluster {i}", alpha=0.85, s=80, color=colors_k[i], edgecolors="#0f172a")
            for _, row in sub.iterrows():
                ax.annotate(row["state_ut"],
                            (row["hdi_2019"], row["headcount_2019_21"]),
                            fontsize=6.5, ha="left", color="#cbd5e1")
        ax.set_xlabel("HDI 2019"); ax.set_ylabel("MPI Headcount 2019-21 (%)")
        ax.set_title("State Development Segments (K-Means, k=3)")
        ax.legend()
        plt.tight_layout()
        st.pyplot(fig)
        plt.close()

        st.markdown("#### Cluster Summary")
        st.dataframe(cluster_summary.style.background_gradient(cmap="RdYlGn_r", subset=["headcount_2019_21"]))

        st.markdown("#### Risk Segmentation")
        risk_df = model_df[["state_ut", "headcount_2019_21", "hdi_2019", "RiskSegment"]]\
                    .sort_values("headcount_2019_21", ascending=False)
        st.dataframe(
            risk_df.style.applymap(
                lambda v: "background-color:#7f1d1d; color:white" if v == "High Risk"
                          else ("background-color:#78350f; color:white" if v == "Medium Risk"
                                else "background-color:#14532d; color:white"),
                subset=["RiskSegment"]
            )
        )


# ══════════════════════════════════════════════════════════════
# SECTION: TOPSIS
# ══════════════════════════════════════════════════════════════
elif section == "🏆 TOPSIS Ranking":
    st.markdown('<div class="section-header">TOPSIS — Multi-Criteria Development Ranking</div>', unsafe_allow_html=True)
    st.markdown("""<div class="insight-box">
    Weights: HDI 2023 (40%) | MPI Headcount (35%) | Change in MPI (25%)<br>
    Higher TOPSIS score = better overall development.
    </div>""", unsafe_allow_html=True)

    topsis_sorted = model_df.sort_values("TOPSIS_Score", ascending=True)
    bar_colors = ["#2ecc71" if v >= 0.6 else "#f39c12" if v >= 0.4 else "#e74c3c"
                  for v in topsis_sorted["TOPSIS_Score"]]

    fig, ax = plt.subplots(figsize=(10, 8))
    ax.barh(topsis_sorted["state_ut"], topsis_sorted["TOPSIS_Score"],
            color=bar_colors, edgecolor="#0f172a", height=0.7)
    ax.axvline(0.5, color="#e2e8f0", linestyle="--", linewidth=0.8, label="Midpoint 0.5")
    ax.set_title("TOPSIS Development Score by State/UT\n(Higher = Better Developed)", fontsize=13)
    ax.set_xlabel("TOPSIS Score")
    ax.legend()
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### 🏆 Top 10 Best Developed")
        top10 = model_df.nlargest(10, "TOPSIS_Score")[
            ["state_ut", "hdi_2023", "headcount_2019_21", "TOPSIS_Score"]].round(3)
        st.dataframe(top10, hide_index=True)
    with col2:
        st.markdown("#### 🔻 Top 10 Least Developed")
        bot10 = model_df.nsmallest(10, "TOPSIS_Score")[
            ["state_ut", "hdi_2023", "headcount_2019_21", "TOPSIS_Score"]].round(3)
        st.dataframe(bot10, hide_index=True)


# ══════════════════════════════════════════════════════════════
# SECTION: KEY FINDINGS
# ══════════════════════════════════════════════════════════════
elif section == "📋 Key Findings":
    st.markdown('<div class="section-header">Key Findings Summary</div>', unsafe_allow_html=True)

    corr = merged["hdi_2019"].corr(merged["headcount_2019_21"])
    best  = mpi.loc[mpi["change_pct"].idxmin()]
    worst = mpi.loc[mpi["change_pct"].idxmax()]

    findings = [
        ("1. National Average", f"Average MPI headcount (2019-21): **{mpi['headcount_2019_21'].mean():.2f}%**"),
        ("2. Most Impoverished (Top 3)",
         " | ".join(f"{r['state_ut']} ({r['headcount_2019_21']:.1f}%)"
                    for _, r in mpi.nlargest(3, "headcount_2019_21").iterrows())),
        ("3. Least Impoverished (Top 3)",
         " | ".join(f"{r['state_ut']} ({r['headcount_2019_21']:.1f}%)"
                    for _, r in mpi.nsmallest(3, "headcount_2019_21").iterrows())),
        ("4. Best Poverty Reducer", f"**{best['state_ut']}** — {best['change_pct']:.2f} pp"),
        ("5. Worst Performer", f"**{worst['state_ut']}** — +{worst['change_pct']:.2f} pp"),
        ("6. HDI–MPI Correlation", f"**{corr:.3f}** — strong negative (higher HDI → lower poverty)"),
        ("7. ML Model AUC-ROC", f"Logistic Regression AUC: **{auc:.4f}**"),
        ("8. Risk Segment Distribution",
         " | ".join(f"{seg}: {cnt}" for seg, cnt in model_df["RiskSegment"].value_counts().items())),
        ("9. Top TOPSIS State",
         f"**{model_df.loc[model_df['TOPSIS_Score'].idxmax(), 'state_ut']}** "
         f"(score: {model_df['TOPSIS_Score'].max():.3f})"),
        ("10. Lowest TOPSIS State",
         f"**{model_df.loc[model_df['TOPSIS_Score'].idxmin(), 'state_ut']}** "
         f"(score: {model_df['TOPSIS_Score'].min():.3f})"),
    ]

    for title, body in findings:
        with st.expander(title):
            st.markdown(body)

    # Download model button
    st.markdown("---")
    st.markdown("#### 💾 Download Trained Models")
    col1, col2, col3 = st.columns(3)

    for col, obj, fname in [
        (col1, lr_model, "model_lr_mpi.pkl"),
        (col2, scaler,   "scaler_mpi.pkl"),
        (col3, kmeans,   "model_kmeans_mpi.pkl"),
    ]:
        buf = io.BytesIO()
        pickle.dump(obj, buf)
        buf.seek(0)
        col.download_button(f"⬇ {fname}", buf, file_name=fname, mime="application/octet-stream")
