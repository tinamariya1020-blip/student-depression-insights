"""
dashboard.py – Student Depression Insights Dashboard
======================================================
Interactive Streamlit dashboard for exploring the student depression dataset.

⚠️ SIMULATED DATA NOTICE: The columns `Social Media Hours Per Day`,
`Content Watched`, and `Social Activity Level` are SIMULATED and do not
reflect real survey responses. Patterns in those features are not real findings.

Academic use only. Not a clinical or diagnostic tool.
"""

import math

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import chi2_contingency, pointbiserialr, rankdata

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Student Depression Insights Dashboard",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Colorblind-friendly palette
# ---------------------------------------------------------------------------
PALETTE = {
    "depressed": "#E07B39",      # orange
    "not_depressed": "#4878D0",  # blue
    "neutral": "#6ACC65",
    "accent": "#D65F5F",
    "seq": px.colors.sequential.Blues,
}
BINARY_COLORS = [PALETTE["not_depressed"], PALETTE["depressed"]]

# ---------------------------------------------------------------------------
# Data loading & caching
# ---------------------------------------------------------------------------

@st.cache_data
def load_data() -> pd.DataFrame:
    """Load cleaned CSV (no id column, no CGPA=0 rows) and return DataFrame."""
    df = pd.read_csv("student_depression_dataset_cleaned.csv")
    return df


def age_group(age: int) -> str:
    """Bin age into labelled groups."""
    if age <= 22:
        return "18–22"
    elif age <= 26:
        return "23–26"
    elif age <= 30:
        return "27–30"
    else:
        return "31+"


# ---------------------------------------------------------------------------
# Cramer's V helper
# ---------------------------------------------------------------------------

def cramers_v(x: pd.Series, y: pd.Series) -> float:
    """Compute Cramer's V association between two categorical/integer series."""
    ct = pd.crosstab(x, y)
    n = ct.values.sum()
    if n == 0:
        return 0.0
    chi2 = 0.0
    expected = np.outer(ct.sum(axis=1), ct.sum(axis=0)) / n
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            e = expected[i, j]
            if e > 0:
                chi2 += (ct.values[i, j] - e) ** 2 / e
    phi2 = chi2 / n
    r, k = ct.shape
    phi2_corr = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    r_corr = r - (r - 1) ** 2 / (n - 1)
    k_corr = k - (k - 1) ** 2 / (n - 1)
    denom = min(k_corr - 1, r_corr - 1)
    if denom <= 0:
        return 0.0
    return math.sqrt(phi2_corr / denom)


def rank_biserial(numeric: pd.Series, binary: pd.Series) -> float:
    """Compute rank-biserial correlation between a numeric and a binary series."""
    group1 = numeric[binary == 1].dropna().values
    group0 = numeric[binary == 0].dropna().values
    n1, n0 = len(group1), len(group0)
    if n1 == 0 or n0 == 0:
        return 0.0
    all_vals = np.concatenate([group1, group0])
    all_ranks = rankdata(all_vals)
    r1 = all_ranks[:n1].sum()
    r0 = all_ranks[n1:].sum()
    u1 = r1 - n1 * (n1 + 1) / 2
    u0 = r0 - n0 * (n0 + 1) / 2
    return (u1 - u0) / (n1 * n0)


# ---------------------------------------------------------------------------
# Shared helper utilities
# ---------------------------------------------------------------------------

def iqr_outlier_count(series: pd.Series) -> int:
    """Return the number of IQR-rule outliers in a numeric series."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return int(((series < q1 - 1.5 * iqr) | (series > q3 + 1.5 * iqr)).sum())


def sig_label(p: float) -> str:
    """Return a plain-language significance label for a p-value."""
    if p < 0.001:
        return "Highly significant (p < 0.001)"
    elif p < 0.01:
        return "Very significant (p < 0.01)"
    elif p < 0.05:
        return "Significant (p < 0.05)"
    else:
        return "Not significant (p ≥ 0.05)"


def missing_summary(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a DataFrame with missing value counts and percentages per column."""
    n = len(frame)
    miss = frame.isnull().sum()
    pct = (miss / n * 100).round(2)
    return pd.DataFrame({"Column": miss.index, "Missing Count": miss.values,
                         "Missing %": pct.values})


def class_imbalance_ratio(series: pd.Series) -> float:
    """Return majority-to-minority class ratio for a binary series."""
    vc = series.value_counts()
    if len(vc) < 2 or vc.iloc[1] == 0:
        return float("inf")
    return round(vc.iloc[0] / vc.iloc[1], 2)


def render_limitations(frame: pd.DataFrame, col: str, r_val: float, p_val: float,
                       extra_rows: list | None = None) -> None:
    """
    Render an expander with a limitations table.

    Parameters
    ----------
    frame : pd.DataFrame  – the current filtered dataframe
    col   : str           – the numeric column being analysed
    r_val : float         – correlation coefficient
    p_val : float         – p-value for the correlation
    extra_rows : list     – additional [Limitation, Evidence, Impact] rows
    """
    n = len(frame)
    miss_count = int(frame[col].isnull().sum())
    miss_pct = round(miss_count / n * 100, 2) if n > 0 else 0.0
    dep_counts = frame["Depression"].value_counts()
    min_class = int(dep_counts.min()) if len(dep_counts) > 0 else 0
    imb_ratio = class_imbalance_ratio(frame["Depression"])
    outliers = iqr_outlier_count(frame[col])
    r2 = round(r_val ** 2 * 100, 2)

    rows = [
        ["Missing values", f"{miss_count} missing ({miss_pct}%)", "Low" if miss_pct < 1 else "Medium"],
        ["Sample size (smallest group)", f"{min_class} students", "Low" if min_class > 100 else "High"],
        ["Class imbalance", f"Majority:Minority = {imb_ratio}:1", "Medium" if imb_ratio > 1.5 else "Low"],
        ["Outliers (IQR rule)", f"{outliers} outliers in '{col}'", "Medium" if outliers > 10 else "Low"],
        ["Correlation ≠ causation",
         f"r = {round(r_val, 2)}, p = {round(p_val, 4)}, r² = {r2}% variance explained",
         "High — direction of effect unknown"],
    ]
    if extra_rows:
        rows.extend(extra_rows)

    lim_df = pd.DataFrame(rows, columns=["Limitation", "Numerical Evidence", "Impact"])
    with st.expander("⚠️ Limitations for this chart"):
        st.table(lim_df)


# ---------------------------------------------------------------------------
# Load & prepare base data
# ---------------------------------------------------------------------------
raw_df = load_data()
raw_df["Age Group"] = raw_df["Age"].apply(age_group)

TOP_CITIES = raw_df["City"].value_counts().head(15).index.tolist()

# ---------------------------------------------------------------------------
# Sidebar filters
# ---------------------------------------------------------------------------
st.sidebar.header("🔍 Filters")

gender_opts = ["All"] + sorted(raw_df["Gender"].unique().tolist())
sel_gender = st.sidebar.selectbox("Gender", gender_opts)

age_min, age_max = int(raw_df["Age"].min()), int(raw_df["Age"].max())
sel_age = st.sidebar.slider("Age range", age_min, age_max, (age_min, age_max))

degree_opts = sorted(raw_df["Degree"].unique().tolist())
sel_degree = st.sidebar.multiselect("Degree", degree_opts, default=degree_opts)

city_opts = ["All"] + TOP_CITIES
sel_city = st.sidebar.selectbox("City (top 15)", city_opts)

sleep_opts = ["All"] + [str(v) for v in sorted(raw_df["Sleep Duration"].unique())]
sel_sleep = st.sidebar.selectbox("Sleep Duration (hrs)", sleep_opts)

ap_opts = ["All"] + [str(v) for v in sorted(raw_df["Academic Pressure"].unique())]
sel_ap = st.sidebar.selectbox("Academic Pressure (1–5)", ap_opts)

fs_opts = ["All"] + [str(v) for v in sorted(raw_df["Financial Stress"].unique())]
sel_fs = st.sidebar.selectbox("Financial Stress (1–5)", fs_opts)

# Apply filters
df = raw_df.copy()
if sel_gender != "All":
    df = df[df["Gender"] == sel_gender]
df = df[(df["Age"] >= sel_age[0]) & (df["Age"] <= sel_age[1])]
if sel_degree:
    df = df[df["Degree"].isin(sel_degree)]
if sel_city != "All":
    df = df[df["City"] == sel_city]
if sel_sleep != "All":
    df = df[df["Sleep Duration"] == float(sel_sleep)]
if sel_ap != "All":
    df = df[df["Academic Pressure"] == int(sel_ap)]
if sel_fs != "All":
    df = df[df["Financial Stress"] == int(sel_fs)]

n_filtered = len(df)
if n_filtered == 0:
    st.warning("No rows match the current filters. Please adjust the sidebar.")
    st.stop()

# ---------------------------------------------------------------------------
# Page title
# ---------------------------------------------------------------------------
st.title("🎓 Student Depression Insights Dashboard")
st.caption(
    "Showing **{:,}** of {:,} students after filters. "
    "Academic use only — not a clinical or diagnostic tool.".format(n_filtered, len(raw_df))
)

# ---------------------------------------------------------------------------
# Tabs
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Overview",
    "⚠️ Key Risk Factors",
    "📈 Distributions",
    "🔬 Simulated Features",
    "💡 Insights & Limitations",
])

# ============================================================
# TAB 1 – OVERVIEW
# ============================================================
with tab1:
    st.subheader("Dataset Overview")

    total = len(df)
    dep_rate = df["Depression"].mean() * 100
    avg_ap = df["Academic Pressure"].mean()
    avg_sleep = df["Sleep Duration"].mean()
    pct_suicidal = (df["Have you ever had suicidal thoughts ?"] == "Yes").mean() * 100

    # KPI cards
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Students", f"{total:,}")
    c2.metric("Depression Rate", f"{dep_rate:.1f}%")
    c3.metric("Avg Academic Pressure", f"{avg_ap:.2f} / 5")
    c4.metric("Avg Sleep (hrs)", f"{avg_sleep:.2f}")
    c5.metric("% Suicidal Thoughts", f"{pct_suicidal:.1f}%")

    st.markdown("---")

    # ── Chart 1: Donut ──────────────────────────────────────────────────────
    st.subheader("Depression Split")
    col_left, col_right = st.columns([1, 1])

    with col_left:
        donut_counts = df["Depression"].value_counts().reset_index()
        donut_counts.columns = ["Depression", "Count"]
        donut_counts["Label"] = donut_counts["Depression"].map({1: "Depressed", 0: "Not Depressed"})
        fig_donut = px.pie(
            donut_counts,
            values="Count",
            names="Label",
            hole=0.5,
            color="Label",
            color_discrete_map={"Depressed": PALETTE["depressed"], "Not Depressed": PALETTE["not_depressed"]},
            title="Depression vs Not Depressed",
        )
        fig_donut.update_traces(textposition="outside", textinfo="percent+label")
        fig_donut.update_layout(showlegend=False, margin=dict(t=50, b=20))
        st.plotly_chart(fig_donut, width='stretch')

        # Caption
        n_dep = int(df["Depression"].sum())
        n_not = total - n_dep
        st.caption(
            f"This donut chart shows how many students in the current selection are classified as "
            f"depressed versus not depressed. Out of {total:,} students, {n_dep:,} ({dep_rate:.1f}%) "
            f"are classified as depressed."
        )

        # Statistics table
        imb_ratio = class_imbalance_ratio(df["Depression"])
        donut_stats = pd.DataFrame({
            "Metric": ["Total students", "Depressed (count)", "Not depressed (count)",
                       "Depression rate (%)", "Class imbalance ratio (maj:min)"],
            "Value": [total, n_dep, n_not, round(dep_rate, 2), imb_ratio],
        })
        st.dataframe(donut_stats, hide_index=True, use_container_width=True)

        # Key Insights
        st.subheader("Key Insights")
        majority_label = "Depressed" if dep_rate >= 50 else "Not Depressed"
        minority_pct = round(100 - dep_rate, 2) if dep_rate >= 50 else round(dep_rate, 2)
        st.markdown(
            f"- **{dep_rate:.1f}%** of the {total:,} selected students are classified as depressed.\n"
            f"- The dataset is {'imbalanced' if imb_ratio > 1.5 else 'roughly balanced'} "
            f"with a {imb_ratio}:1 majority-to-minority ratio.\n"
            f"- The minority class has {min(n_dep, n_not):,} students — "
            f"{'sufficient' if min(n_dep, n_not) > 200 else 'small'} for analysis.\n"
            f"- Approximately **{pct_suicidal:.1f}%** of all selected students reported "
            f"having had suicidal thoughts.\n"
            f"- Average academic pressure in this selection is **{avg_ap:.2f} / 5**."
        )

        # Limitations
        lim_donut = pd.DataFrame([
            ["Missing values in Depression", f"{int(df['Depression'].isnull().sum())} missing", "Low"],
            ["Class imbalance", f"{imb_ratio}:1 ratio", "Medium — models may favour majority"],
            ["Sample size", f"{total:,} students after filters", "Low" if total > 500 else "High"],
            ["Label quality", "No validated clinical instrument (e.g., PHQ-9) used", "High"],
            ["Correlation ≠ causation", "Descriptive proportions only; no causal claim", "High"],
        ], columns=["Limitation", "Numerical Evidence", "Impact"])
        with st.expander("⚠️ Limitations for this chart"):
            st.table(lim_donut)

    # ── Chart 2: Depression Rate by Gender & Age Group ──────────────────────
    with col_right:
        gender_rate = (
            df.groupby("Gender")["Depression"].mean().mul(100).reset_index()
        )
        gender_rate.columns = ["Category", "Depression Rate (%)"]
        gender_rate.insert(0, "Group", "Gender")

        age_rate = (
            df.groupby("Age Group")["Depression"].mean().mul(100).reset_index()
        )
        age_rate.columns = ["Category", "Depression Rate (%)"]
        age_rate.insert(0, "Group", "Age Group")
        age_order = ["18–22", "23–26", "27–30", "31+"]
        age_rate["Category"] = pd.Categorical(age_rate["Category"], categories=age_order, ordered=True)
        age_rate = age_rate.sort_values("Category")

        combined = pd.concat([gender_rate, age_rate], ignore_index=True)
        fig_bar = px.bar(
            combined,
            x="Category",
            y="Depression Rate (%)",
            color="Group",
            barmode="group",
            title="Depression Rate by Gender and Age Group",
            labels={"Category": "Group / Age", "Depression Rate (%)": "Depression Rate (%)"},
            color_discrete_sequence=[PALETTE["depressed"], PALETTE["not_depressed"]],
        )
        fig_bar.update_layout(legend_title="Breakdown", yaxis_range=[0, 100])
        st.plotly_chart(fig_bar, width='stretch')

        # Caption
        highest_age = age_rate.loc[age_rate["Depression Rate (%)"].idxmax(), "Category"]
        highest_age_pct = round(age_rate["Depression Rate (%)"].max(), 2)
        st.caption(
            f"This bar chart compares depression rates across genders and age groups. "
            f"The age group with the highest depression rate in this selection is "
            f"**{highest_age}** at **{highest_age_pct}%**."
        )

        # Statistics table
        gender_tbl = gender_rate.copy()
        gender_tbl["Depression Rate (%)"] = gender_tbl["Depression Rate (%)"].round(2)
        gender_tbl = gender_tbl.rename(columns={"Category": "Gender"})
        gender_tbl = gender_tbl[["Gender", "Depression Rate (%)"]].copy()

        age_tbl = age_rate.copy()
        age_tbl["Depression Rate (%)"] = age_tbl["Depression Rate (%)"].round(2)
        age_tbl["Category"] = age_tbl["Category"].astype(str)
        age_tbl = age_tbl.rename(columns={"Category": "Age Group"})
        age_tbl = age_tbl[["Age Group", "Depression Rate (%)"]].copy()

        st.markdown("**Gender breakdown**")
        st.dataframe(gender_tbl, hide_index=True, use_container_width=True)
        st.markdown("**Age group breakdown**")
        st.dataframe(age_tbl, hide_index=True, use_container_width=True)

        # Key Insights
        st.subheader("Key Insights")
        gender_max_row = gender_rate.loc[gender_rate["Depression Rate (%)"].idxmax()]
        gender_min_row = gender_rate.loc[gender_rate["Depression Rate (%)"].idxmin()]
        gender_diff = round(gender_max_row["Depression Rate (%)"] - gender_min_row["Depression Rate (%)"], 2)
        age_min_row = age_rate.loc[age_rate["Depression Rate (%)"].idxmin()]

        # Group counts for age
        age_counts = df.groupby("Age Group")["Depression"].count()
        largest_age_grp = age_counts.idxmax() if len(age_counts) > 0 else "N/A"
        largest_age_n = int(age_counts.max()) if len(age_counts) > 0 else 0

        st.markdown(
            f"- **{gender_max_row['Category']}** students have the highest depression rate "
            f"at **{gender_max_row['Depression Rate (%)']:.2f}%**, compared to "
            f"**{gender_min_row['Depression Rate (%)']:.2f}%** for {gender_min_row['Category']} "
            f"(difference: {gender_diff} pp).\n"
            f"- The age group **{highest_age}** shows the highest depression rate "
            f"(**{highest_age_pct}%**) among all age bands.\n"
            f"- The age group with the lowest depression rate is **{age_min_row['Category']}** "
            f"at **{age_min_row['Depression Rate (%)']:.2f}%**.\n"
            f"- The largest age group by sample size is **{largest_age_grp}** "
            f"with **{largest_age_n:,}** students.\n"
            f"- Gender differences are {'notable' if gender_diff > 10 else 'modest'} "
            f"({gender_diff} percentage points between genders)."
        )

        # Limitations
        age_group_counts = df.groupby("Age Group")["Depression"].count()
        min_age_grp_n = int(age_group_counts.min()) if len(age_group_counts) > 0 else 0
        gender_counts = df["Gender"].value_counts()
        min_gender_n = int(gender_counts.min()) if len(gender_counts) > 0 else 0

        lim_bar = pd.DataFrame([
            ["Small subgroups", f"Smallest age group: {min_age_grp_n} students", "High if < 30"],
            ["Small gender group", f"Smallest gender group: {min_gender_n} students", "Medium"],
            ["Correlation ≠ causation", "Depression rate differences; no causal inference", "High"],
            ["Class imbalance", f"{imb_ratio}:1 ratio", "Medium"],
            ["Self-report bias", "Age and gender self-reported", "Medium"],
        ], columns=["Limitation", "Numerical Evidence", "Impact"])
        with st.expander("⚠️ Limitations for this chart"):
            st.table(lim_bar)

# ============================================================
# TAB 2 – KEY RISK FACTORS
# ============================================================
with tab2:
    st.subheader("Key Risk Factors")

    def dep_rate_bar(col: str, title: str, sort_by_x: bool = True):
        """Return a bar chart of depression rate by column value."""
        g = df.groupby(col)["Depression"].mean().mul(100).reset_index()
        g.columns = [col, "Depression Rate (%)"]
        if sort_by_x:
            g = g.sort_values(col)
        else:
            g = g.sort_values("Depression Rate (%)", ascending=False)
        fig = px.bar(
            g, x=col, y="Depression Rate (%)",
            title=title,
            labels={"Depression Rate (%)": "Depression Rate (%)"},
            color="Depression Rate (%)",
            color_continuous_scale="Oranges",
        )
        fig.update_coloraxes(showscale=False)
        fig.update_layout(yaxis_range=[0, 100])
        return fig

    # ── Chart: Academic Pressure ──────────────────────────────────────────
    st.subheader("Academic Pressure vs Depression")
    r1c1, r1c2 = st.columns([1, 1])
    with r1c1:
        st.plotly_chart(dep_rate_bar("Academic Pressure", "Depression Rate by Academic Pressure (1–5)"),
                        width='stretch')

        ap_rates = df.groupby("Academic Pressure")["Depression"].mean().mul(100)
        ap_counts = df.groupby("Academic Pressure")["Depression"].count()
        st.caption(
            "This bar chart shows the percentage of students classified as depressed at each "
            "level of academic pressure (1 = lowest, 5 = highest). "
            f"Pressure level 5 has a depression rate of **{ap_rates.get(5, float('nan')):.1f}%**."
        )

        ap_r, ap_p = pointbiserialr(df["Depression"], df["Academic Pressure"])
        ap_stats = pd.DataFrame({
            "Metric": ["Min pressure level", "Max pressure level",
                       "Depression rate at level 1 (%)", "Depression rate at level 5 (%)",
                       "Point-biserial r", "p-value", "Significance"],
            "Value": [
                int(df["Academic Pressure"].min()),
                int(df["Academic Pressure"].max()),
                round(ap_rates.get(1, float("nan")), 2),
                round(ap_rates.get(5, float("nan")), 2),
                round(ap_r, 4),
                round(ap_p, 4),
                sig_label(ap_p),
            ],
        })
        st.dataframe(ap_stats, hide_index=True, use_container_width=True)

        st.subheader("Key Insights")
        ap_low_rate = round(ap_rates.get(1, float("nan")), 2)
        ap_high_rate = round(ap_rates.get(5, float("nan")), 2)
        ap_diff = round(ap_high_rate - ap_low_rate, 2)
        ap_r2 = round(ap_r ** 2 * 100, 2)
        st.markdown(
            f"- Students at pressure level **5** have a depression rate of **{ap_high_rate}%**, "
            f"versus **{ap_low_rate}%** at level 1 — a difference of **{ap_diff} percentage points**.\n"
            f"- The point-biserial correlation is **r = {round(ap_r, 4)}** "
            f"(p = {round(ap_p, 4)}), which is {sig_label(ap_p).lower()}.\n"
            f"- Academic pressure explains **{ap_r2}%** of the variance in depression (r²).\n"
            f"- The largest group by count is pressure level "
            f"**{int(ap_counts.idxmax())}** with **{int(ap_counts.max())}** students.\n"
            f"- Each unit increase in academic pressure is associated with higher depression rates, "
            f"suggesting a dose-response relationship."
        )
        render_limitations(df, "Academic Pressure", ap_r, ap_p)

    # ── Chart: Financial Stress ───────────────────────────────────────────
    with r1c2:
        st.plotly_chart(dep_rate_bar("Financial Stress", "Depression Rate by Financial Stress (1–5)"),
                        width='stretch')

        fs_rates = df.groupby("Financial Stress")["Depression"].mean().mul(100)
        fs_counts = df.groupby("Financial Stress")["Depression"].count()
        st.caption(
            "This bar chart shows depression rates at each level of financial stress. "
            f"The highest financial stress group (level 5) has a depression rate of "
            f"**{fs_rates.get(5, float('nan')):.1f}%**."
        )

        fs_r, fs_p = pointbiserialr(df["Depression"], df["Financial Stress"])
        fs_stats = pd.DataFrame({
            "Metric": ["Depression rate at level 1 (%)", "Depression rate at level 5 (%)",
                       "Point-biserial r", "p-value", "Significance", "r² (variance explained %)"],
            "Value": [
                round(fs_rates.get(1, float("nan")), 2),
                round(fs_rates.get(5, float("nan")), 2),
                round(fs_r, 4),
                round(fs_p, 4),
                sig_label(fs_p),
                round(fs_r ** 2 * 100, 2),
            ],
        })
        st.dataframe(fs_stats, hide_index=True, use_container_width=True)

        st.subheader("Key Insights")
        fs_low = round(fs_rates.get(1, float("nan")), 2)
        fs_high = round(fs_rates.get(5, float("nan")), 2)
        st.markdown(
            f"- Financial stress level 5 has a depression rate of **{fs_high}%** vs "
            f"**{fs_low}%** at level 1 (difference: **{round(fs_high - fs_low, 2)} pp**).\n"
            f"- Correlation: r = **{round(fs_r, 4)}**, p = **{round(fs_p, 4)}** → {sig_label(fs_p).lower()}.\n"
            f"- Financial stress explains **{round(fs_r**2*100, 2)}%** of depression variance (r²).\n"
            f"- The most common financial stress level is **{int(fs_counts.idxmax())}** "
            f"({int(fs_counts.max())} students).\n"
            f"- Each step increase in financial stress is associated with higher depression rates."
        )
        render_limitations(df, "Financial Stress", fs_r, fs_p)

    # ── Chart: Study Satisfaction & Sleep Duration ────────────────────────
    r2c1, r2c2 = st.columns([1, 1])
    with r2c1:
        st.plotly_chart(dep_rate_bar("Study Satisfaction", "Depression Rate by Study Satisfaction (1–5)"),
                        width='stretch')

        ss_rates = df.groupby("Study Satisfaction")["Depression"].mean().mul(100)
        ss_counts = df.groupby("Study Satisfaction")["Depression"].count()
        ss_r, ss_p = pointbiserialr(df["Depression"], df["Study Satisfaction"])

        st.caption(
            "This bar chart shows how depression rates vary across levels of study satisfaction. "
            f"Students with the lowest satisfaction (level 1) have a depression rate of "
            f"**{ss_rates.get(1, float('nan')):.1f}%**."
        )

        ss_stats = pd.DataFrame({
            "Metric": ["Depression rate at satisfaction 1 (%)", "Depression rate at satisfaction 5 (%)",
                       "Point-biserial r", "p-value", "Significance", "r² (%)"],
            "Value": [
                round(ss_rates.get(1, float("nan")), 2),
                round(ss_rates.get(5, float("nan")), 2),
                round(ss_r, 4),
                round(ss_p, 4),
                sig_label(ss_p),
                round(ss_r ** 2 * 100, 2),
            ],
        })
        st.dataframe(ss_stats, hide_index=True, use_container_width=True)

        st.subheader("Key Insights")
        ss_low = round(ss_rates.get(1, float("nan")), 2)
        ss_high = round(ss_rates.get(5, float("nan")), 2)
        st.markdown(
            f"- Students with satisfaction level 1 have a depression rate of **{ss_low}%** vs "
            f"**{ss_high}%** at level 5 (difference: **{round(ss_low - ss_high, 2)} pp**).\n"
            f"- Correlation: r = **{round(ss_r, 4)}**, p = **{round(ss_p, 4)}** → {sig_label(ss_p).lower()}.\n"
            f"- Study satisfaction explains **{round(ss_r**2*100, 2)}%** of depression variance.\n"
            f"- The most common satisfaction level is **{int(ss_counts.idxmax())}** "
            f"({int(ss_counts.max())} students).\n"
            f"- Higher study satisfaction is associated with lower depression rates (inverse relationship)."
        )
        render_limitations(df, "Study Satisfaction", ss_r, ss_p)

    with r2c2:
        st.plotly_chart(dep_rate_bar("Sleep Duration", "Depression Rate by Sleep Duration (hrs)"),
                        width='stretch')

        sl_rates = df.groupby("Sleep Duration")["Depression"].mean().mul(100)
        sl_counts = df.groupby("Sleep Duration")["Depression"].count()
        sl_r, sl_p = pointbiserialr(df["Depression"], df["Sleep Duration"])

        st.caption(
            "This bar chart shows depression rates across different sleep durations. "
            f"Students sleeping the fewest hours have the highest depression rate "
            f"(**{round(sl_rates.iloc[0], 1)}%** at {sl_rates.index[0]} hrs)."
        )

        sl_stats = pd.DataFrame({
            "Metric": ["Min sleep (hrs)", "Max sleep (hrs)",
                       "Depression rate at min sleep (%)", "Depression rate at max sleep (%)",
                       "Point-biserial r", "p-value", "Significance"],
            "Value": [
                round(df["Sleep Duration"].min(), 2),
                round(df["Sleep Duration"].max(), 2),
                round(sl_rates.iloc[0], 2),
                round(sl_rates.iloc[-1], 2),
                round(sl_r, 4),
                round(sl_p, 4),
                sig_label(sl_p),
            ],
        })
        st.dataframe(sl_stats, hide_index=True, use_container_width=True)

        st.subheader("Key Insights")
        sl_min_sleep = round(df["Sleep Duration"].min(), 1)
        sl_max_sleep = round(df["Sleep Duration"].max(), 1)
        sl_min_rate = round(sl_rates.iloc[0], 2)
        sl_max_rate = round(sl_rates.iloc[-1], 2)
        st.markdown(
            f"- At {sl_min_sleep} hrs of sleep, the depression rate is **{sl_min_rate}%**; "
            f"at {sl_max_sleep} hrs it is **{sl_max_rate}%**.\n"
            f"- Correlation: r = **{round(sl_r, 4)}**, p = **{round(sl_p, 4)}** → {sig_label(sl_p).lower()}.\n"
            f"- Sleep explains **{round(sl_r**2*100, 2)}%** of depression variance (r²).\n"
            f"- The most common sleep duration is **{sl_counts.idxmax()} hrs** "
            f"({int(sl_counts.max())} students).\n"
            f"- Less sleep is associated with higher depression rates, but causality is unclear."
        )
        render_limitations(df, "Sleep Duration", sl_r, sl_p)

    # ── Chart: Suicidal Thoughts & Family History ─────────────────────────
    r3c1, r3c2 = st.columns([1, 1])
    with r3c1:
        st.plotly_chart(dep_rate_bar("Have you ever had suicidal thoughts ?",
                                     "Depression Rate by Suicidal Thoughts History", sort_by_x=False),
                        width='stretch')

        sui_rates = df.groupby("Have you ever had suicidal thoughts ?")["Depression"].mean().mul(100)
        sui_counts = df.groupby("Have you ever had suicidal thoughts ?")["Depression"].count()
        sui_yes = round(sui_rates.get("Yes", float("nan")), 2)
        sui_no = round(sui_rates.get("No", float("nan")), 2)
        sui_cv = cramers_v(df["Have you ever had suicidal thoughts ?"], df["Depression"])

        st.caption(
            "This bar chart compares depression rates between students who have and have not "
            "reported suicidal thoughts. "
            f"Students who reported suicidal thoughts have a depression rate of **{sui_yes}%**."
        )

        sui_stats = pd.DataFrame({
            "Metric": ["Depression rate — Yes (%)", "Depression rate — No (%)",
                       "Difference (pp)", "Count — Yes", "Count — No",
                       "Cramer's V", "Relative risk (Yes vs No)"],
            "Value": [
                sui_yes, sui_no,
                round(sui_yes - sui_no, 2),
                int(sui_counts.get("Yes", 0)),
                int(sui_counts.get("No", 0)),
                round(sui_cv, 4),
                round(sui_yes / sui_no, 2) if sui_no > 0 else "N/A",
            ],
        })
        st.dataframe(sui_stats, hide_index=True, use_container_width=True)

        st.subheader("Key Insights")
        pct_sui_yes = round((df["Have you ever had suicidal thoughts ?"] == "Yes").mean() * 100, 2)
        st.markdown(
            f"- Students who reported suicidal thoughts have a depression rate of **{sui_yes}%** "
            f"versus **{sui_no}%** for those who did not — a gap of "
            f"**{round(sui_yes - sui_no, 2)} percentage points**.\n"
            f"- **{pct_sui_yes}%** of selected students reported having had suicidal thoughts.\n"
            f"- Cramer's V = **{round(sui_cv, 4)}** indicates a "
            f"{'strong' if sui_cv > 0.3 else 'moderate' if sui_cv > 0.1 else 'weak'} association.\n"
            f"- Students with suicidal thoughts are "
            f"**{round(sui_yes/sui_no, 2) if sui_no > 0 else 'N/A'}× more likely** to be classified as depressed.\n"
            f"- ⚠️ This feature may overlap with the target variable — use with caution in models."
        )

        lim_sui = pd.DataFrame([
            ["Leakage risk", "Suicidal thoughts overlaps with depression label", "High — may inflate model accuracy"],
            ["Sample — Yes group", f"{int(sui_counts.get('Yes', 0))} students", "Medium"],
            ["Self-report bias", "Sensitive topic — likely under-reported", "High"],
            ["Class imbalance", f"{class_imbalance_ratio(df['Depression'])}:1 ratio", "Medium"],
            ["Correlation ≠ causation", f"Cramer's V = {round(sui_cv, 4)}", "High"],
        ], columns=["Limitation", "Numerical Evidence", "Impact"])
        with st.expander("⚠️ Limitations for this chart"):
            st.table(lim_sui)

    with r3c2:
        st.plotly_chart(dep_rate_bar("Family History of Mental Illness",
                                     "Depression Rate by Family History of Mental Illness", sort_by_x=False),
                        width='stretch')

        fh_rates = df.groupby("Family History of Mental Illness")["Depression"].mean().mul(100)
        fh_counts = df.groupby("Family History of Mental Illness")["Depression"].count()
        fh_yes = round(fh_rates.get("Yes", float("nan")), 2)
        fh_no = round(fh_rates.get("No", float("nan")), 2)
        fh_cv = cramers_v(df["Family History of Mental Illness"], df["Depression"])

        st.caption(
            "This bar chart compares depression rates for students with and without a family "
            "history of mental illness. "
            f"Students with family history have a depression rate of **{fh_yes}%**."
        )

        fh_stats = pd.DataFrame({
            "Metric": ["Depression rate — Yes (%)", "Depression rate — No (%)",
                       "Difference (pp)", "Count — Yes", "Count — No", "Cramer's V"],
            "Value": [
                fh_yes, fh_no,
                round(fh_yes - fh_no, 2),
                int(fh_counts.get("Yes", 0)),
                int(fh_counts.get("No", 0)),
                round(fh_cv, 4),
            ],
        })
        st.dataframe(fh_stats, hide_index=True, use_container_width=True)

        st.subheader("Key Insights")
        pct_fh_yes = round((df["Family History of Mental Illness"] == "Yes").mean() * 100, 2)
        st.markdown(
            f"- Students with a family history of mental illness have a depression rate of "
            f"**{fh_yes}%** vs **{fh_no}%** for those without (gap: "
            f"**{round(fh_yes - fh_no, 2)} pp**).\n"
            f"- **{pct_fh_yes}%** of selected students have a family history.\n"
            f"- Cramer's V = **{round(fh_cv, 4)}** indicates a "
            f"{'strong' if fh_cv > 0.3 else 'moderate' if fh_cv > 0.1 else 'weak'} association.\n"
            f"- Students with family history are "
            f"**{round(fh_yes/fh_no, 2) if fh_no > 0 else 'N/A'}× more likely** to be classified as depressed.\n"
            f"- Family history is a known risk factor; however, this dataset may not capture full history."
        )

        lim_fh = pd.DataFrame([
            ["Sample — Yes group", f"{int(fh_counts.get('Yes', 0))} students", "Medium"],
            ["Self-report bias", "Family history is self-reported", "Medium"],
            ["Cramer's V", f"V = {round(fh_cv, 4)}", "Modest association only"],
            ["Correlation ≠ causation", "Cannot infer genetic/environmental causation", "High"],
            ["Class imbalance", f"{class_imbalance_ratio(df['Depression'])}:1 ratio", "Medium"],
        ], columns=["Limitation", "Numerical Evidence", "Impact"])
        with st.expander("⚠️ Limitations for this chart"):
            st.table(lim_fh)

    st.markdown("---")

    # ── Chart: Heatmap ────────────────────────────────────────────────────
    st.subheader("Heatmap: Academic Pressure × Sleep Duration")
    hm = df.groupby(["Academic Pressure", "Sleep Duration"])["Depression"].mean().mul(100).reset_index()
    hm.columns = ["Academic Pressure", "Sleep Duration", "Depression Rate (%)"]
    hm_pivot = hm.pivot(index="Academic Pressure", columns="Sleep Duration", values="Depression Rate (%)")
    hm_pivot = hm_pivot.sort_index(ascending=False)

    fig_hm = px.imshow(
        hm_pivot,
        text_auto=".1f",
        color_continuous_scale="RdYlGn_r",
        title="Depression Rate (%) — Academic Pressure vs Sleep Duration",
        labels={"x": "Sleep Duration (hrs)", "y": "Academic Pressure", "color": "Depression Rate (%)"},
        aspect="auto",
    )
    fig_hm.update_layout(coloraxis_colorbar_title="Dep. Rate %")
    st.plotly_chart(fig_hm, width='stretch')

    # Caption
    hm_max_cell = hm.loc[hm["Depression Rate (%)"].idxmax()]
    hm_min_cell = hm.loc[hm["Depression Rate (%)"].idxmin()]
    st.caption(
        "Each cell shows the depression rate (%) for a combination of academic pressure and sleep "
        "duration. Darker red cells mean higher depression rates. "
        f"The worst combination is pressure **{int(hm_max_cell['Academic Pressure'])}** + "
        f"sleep **{hm_max_cell['Sleep Duration']} hrs** at **{round(hm_max_cell['Depression Rate (%)'], 1)}%**."
    )

    # Statistics table
    hm_stats = pd.DataFrame({
        "Metric": [
            "Overall mean depression rate (%)",
            "Max cell (highest risk) — rate (%)",
            "Max cell — Academic Pressure level",
            "Max cell — Sleep Duration (hrs)",
            "Min cell (lowest risk) — rate (%)",
            "Min cell — Academic Pressure level",
            "Min cell — Sleep Duration (hrs)",
            "Number of non-empty cells",
        ],
        "Value": [
            round(hm["Depression Rate (%)"].mean(), 2),
            round(hm_max_cell["Depression Rate (%)"], 2),
            int(hm_max_cell["Academic Pressure"]),
            hm_max_cell["Sleep Duration"],
            round(hm_min_cell["Depression Rate (%)"], 2),
            int(hm_min_cell["Academic Pressure"]),
            hm_min_cell["Sleep Duration"],
            int(hm["Depression Rate (%)"].notna().sum()),
        ],
    })
    st.dataframe(hm_stats, hide_index=True, use_container_width=True)

    # Key Insights
    st.subheader("Key Insights")
    hm_range = round(hm_max_cell["Depression Rate (%)"] - hm_min_cell["Depression Rate (%)"], 2)
    high5 = hm[hm["Academic Pressure"] == 5]["Depression Rate (%)"].mean()
    low1 = hm[hm["Academic Pressure"] == 1]["Depression Rate (%)"].mean()
    st.markdown(
        f"- The riskiest combination is academic pressure **{int(hm_max_cell['Academic Pressure'])}** "
        f"and **{hm_max_cell['Sleep Duration']} hrs** of sleep, with a depression rate of "
        f"**{round(hm_max_cell['Depression Rate (%)'], 1)}%**.\n"
        f"- The safest combination shows a depression rate of only "
        f"**{round(hm_min_cell['Depression Rate (%)'], 1)}%**.\n"
        f"- The range across all cells is **{hm_range} percentage points**.\n"
        f"- Students at pressure level 5 average **{round(high5, 1)}%** depression rate vs "
        f"**{round(low1, 1)}%** at level 1 (averaged across sleep durations).\n"
        f"- High pressure combined with low sleep consistently produces the worst outcomes."
    )

    # Limitations
    empty_cells = int(hm_pivot.isnull().sum().sum())
    lim_hm = pd.DataFrame([
        ["Empty cells in heatmap", f"{empty_cells} empty combinations", "Medium — gaps in data"],
        ["Small cell counts", "Some combinations may have < 10 students", "High for sparse cells"],
        ["Correlation ≠ causation", f"Rates shown; no causal inference possible", "High"],
        ["Class imbalance", f"{class_imbalance_ratio(df['Depression'])}:1 ratio", "Medium"],
        ["Aggregation hides distribution", "Mean rates hide individual variance", "Medium"],
    ], columns=["Limitation", "Numerical Evidence", "Impact"])
    with st.expander("⚠️ Limitations for this chart"):
        st.table(lim_hm)

    st.markdown("---")

    # ── Chart: Feature Association Strength ──────────────────────────────
    st.subheader("Feature Association Strength with Depression")
    st.caption("Cramer's V for categorical features; rank-biserial correlation for numeric features.")

    numeric_cols = ["Age", "CGPA", "Study Satisfaction", "Sleep Duration",
                    "Study Hours", "Financial Stress", "Academic Pressure"]
    cat_cols = ["Gender", "Have you ever had suicidal thoughts ?",
                "Family History of Mental Illness", "City", "Degree"]

    assoc_rows = []
    target = df["Depression"]

    for col in numeric_cols:
        series = df[col].dropna()
        aligned = target.loc[series.index]
        rb = abs(rank_biserial(series, aligned))
        assoc_rows.append({"Feature": col, "Association": rb, "Type": "Numeric (rank-biserial |r|)"})

    for col in cat_cols:
        series = df[col].dropna()
        aligned = target.loc[series.index]
        cv = cramers_v(series, aligned)
        assoc_rows.append({"Feature": col, "Association": cv, "Type": "Categorical (Cramer's V)"})

    assoc_df = pd.DataFrame(assoc_rows).sort_values("Association", ascending=True)

    fig_assoc = px.bar(
        assoc_df,
        x="Association",
        y="Feature",
        color="Type",
        orientation="h",
        title="Feature Association Strength with Depression (sorted)",
        labels={"Association": "Association Strength", "Feature": "Feature"},
        color_discrete_sequence=[PALETTE["not_depressed"], PALETTE["depressed"]],
    )
    fig_assoc.update_layout(legend_title="Metric", xaxis_range=[0, assoc_df["Association"].max() * 1.15])
    st.plotly_chart(fig_assoc, width='stretch')

    # Caption
    top_feature = assoc_df.iloc[-1]["Feature"]
    top_assoc = round(assoc_df.iloc[-1]["Association"], 4)
    bottom_feature = assoc_df.iloc[0]["Feature"]
    bottom_assoc = round(assoc_df.iloc[0]["Association"], 4)
    st.caption(
        f"This horizontal bar chart ranks every feature by how strongly it is associated with depression. "
        f"The strongest feature is **{top_feature}** (score: {top_assoc}) and the weakest is "
        f"**{bottom_feature}** (score: {bottom_assoc})."
    )

    # Statistics table
    assoc_display = assoc_df[["Feature", "Type", "Association"]].copy()
    assoc_display["Association"] = assoc_display["Association"].round(4)
    assoc_display = assoc_display.sort_values("Association", ascending=False).reset_index(drop=True)
    st.dataframe(assoc_display, hide_index=True, use_container_width=True)

    # Key Insights
    st.subheader("Key Insights")
    top3 = assoc_display.head(3)
    bottom3 = assoc_display.tail(3)
    st.markdown(
        f"- The **strongest** predictor is **{top3.iloc[0]['Feature']}** "
        f"(score = {top3.iloc[0]['Association']}).\n"
        f"- The **2nd** and **3rd** strongest are **{top3.iloc[1]['Feature']}** "
        f"({top3.iloc[1]['Association']}) and **{top3.iloc[2]['Feature']}** ({top3.iloc[2]['Association']}).\n"
        f"- The **weakest** predictor is **{bottom3.iloc[-1]['Feature']}** "
        f"(score = {bottom3.iloc[-1]['Association']}).\n"
        f"- Features with association > 0.1 are worth exploring further; "
        f"**{int((assoc_display['Association'] > 0.1).sum())}** features meet this threshold.\n"
        f"- Rank-biserial and Cramer's V are not directly comparable — use within-type comparisons only."
    )

    lim_assoc = pd.DataFrame([
        ["Mixed metrics", "Rank-biserial vs Cramer's V — not directly comparable", "Medium"],
        ["Sample size", f"{n_filtered:,} students after filters", "Low" if n_filtered > 500 else "High"],
        ["Correlation ≠ causation", "Association scores do not imply causal direction", "High"],
        ["Class imbalance", f"{class_imbalance_ratio(df['Depression'])}:1 ratio", "Medium"],
        ["Simulated features excluded", "Social media cols excluded from this chart", "Low"],
    ], columns=["Limitation", "Numerical Evidence", "Impact"])
    with st.expander("⚠️ Limitations for this chart"):
        st.table(lim_assoc)

# ============================================================
# TAB 3 – DISTRIBUTIONS
# ============================================================
with tab3:
    st.subheader("Distributions of Numeric Features")

    hist_cols = ["Age", "Study Hours", "Sleep Duration"]
    hist_titles = ["Age", "Study Hours per Week", "Sleep Duration (hrs)"]

    dep_label = df["Depression"].map({1: "Depressed", 0: "Not Depressed"})
    df_hist = df.copy()
    df_hist["Depression Label"] = dep_label

    # ── Histograms ────────────────────────────────────────────────────────
    for col, title in zip(hist_cols, hist_titles):
        fig_h = px.histogram(
            df_hist,
            x=col,
            color="Depression Label",
            barmode="overlay",
            opacity=0.65,
            nbins=30,
            title=f"Distribution of {title} by Depression Status",
            labels={col: title, "count": "Count"},
            color_discrete_map={"Depressed": PALETTE["depressed"], "Not Depressed": PALETTE["not_depressed"]},
        )
        fig_h.update_layout(legend_title="Status")
        st.plotly_chart(fig_h, width='stretch')

        # Caption
        dep_mean = round(df[df["Depression"] == 1][col].mean(), 2)
        not_mean = round(df[df["Depression"] == 0][col].mean(), 2)
        st.caption(
            f"This histogram shows the distribution of **{title}** separately for depressed (orange) "
            f"and not-depressed (blue) students. "
            f"Depressed students average **{dep_mean}** vs **{not_mean}** for not-depressed students."
        )

        # Statistics table
        col_r, col_p = pointbiserialr(df["Depression"], df[col])
        dep_grp = df[df["Depression"] == 1][col]
        not_grp = df[df["Depression"] == 0][col]
        col_stats = pd.DataFrame({
            "Metric": ["Count (depressed)", "Count (not depressed)",
                       "Mean (depressed)", "Mean (not depressed)",
                       "Median (depressed)", "Median (not depressed)",
                       "Std Dev (depressed)", "Std Dev (not depressed)",
                       "Point-biserial r", "p-value", "Significance"],
            "Value": [
                int(dep_grp.count()), int(not_grp.count()),
                round(dep_grp.mean(), 2), round(not_grp.mean(), 2),
                round(dep_grp.median(), 2), round(not_grp.median(), 2),
                round(dep_grp.std(), 2), round(not_grp.std(), 2),
                round(col_r, 4), round(col_p, 4),
                sig_label(col_p),
            ],
        })
        st.dataframe(col_stats, hide_index=True, use_container_width=True)

        # Key Insights
        st.subheader("Key Insights")
        mean_diff = round(abs(dep_mean - not_mean), 2)
        col_r2 = round(col_r ** 2 * 100, 2)
        outliers_total = iqr_outlier_count(df[col])
        st.markdown(
            f"- Depressed students have a mean {title} of **{dep_mean}** vs "
            f"**{not_mean}** for not-depressed (difference: **{mean_diff}**).\n"
            f"- Correlation: r = **{round(col_r, 4)}**, p = **{round(col_p, 4)}** → "
            f"{sig_label(col_p).lower()}.\n"
            f"- {title} explains **{col_r2}%** of depression variance (r²).\n"
            f"- There are **{outliers_total}** outliers in this column (IQR rule).\n"
            f"- The overall mean is **{round(df[col].mean(), 2)}** and median is "
            f"**{round(df[col].median(), 2)}**."
        )
        render_limitations(df, col, col_r, col_p)
        st.markdown("---")

    # ── CGPA Histogram ────────────────────────────────────────────────────
    df_cgpa_hist = df_hist.copy()
    fig_cgpa_h = px.histogram(
        df_cgpa_hist,
        x="CGPA",
        color="Depression Label",
        barmode="overlay",
        opacity=0.65,
        nbins=30,
        title="Distribution of CGPA by Depression Status",
        labels={"CGPA": "CGPA", "count": "Count"},
        color_discrete_map={"Depressed": PALETTE["depressed"], "Not Depressed": PALETTE["not_depressed"]},
    )
    fig_cgpa_h.update_layout(legend_title="Status")
    st.plotly_chart(fig_cgpa_h, width='stretch')

    cgpa_dep_mean = round(df[df["Depression"] == 1]["CGPA"].mean(), 2)
    cgpa_not_mean = round(df[df["Depression"] == 0]["CGPA"].mean(), 2)
    st.caption(
        f"This histogram shows how CGPA is distributed across depressed and not-depressed students. "
        f"Depressed students have an average CGPA of **{cgpa_dep_mean}** vs "
        f"**{cgpa_not_mean}** for not-depressed students."
    )

    cgpa_r, cgpa_p = pointbiserialr(df["Depression"], df["CGPA"])
    cgpa_dep = df[df["Depression"] == 1]["CGPA"]
    cgpa_not = df[df["Depression"] == 0]["CGPA"]
    cgpa_stats = pd.DataFrame({
        "Metric": ["Count (depressed)", "Count (not depressed)",
                   "Mean CGPA (depressed)", "Mean CGPA (not depressed)",
                   "Median (depressed)", "Median (not depressed)",
                   "Std Dev (depressed)", "Std Dev (not depressed)",
                   "Min CGPA", "Max CGPA",
                   "Point-biserial r", "p-value", "Significance"],
        "Value": [
            int(cgpa_dep.count()), int(cgpa_not.count()),
            cgpa_dep_mean, cgpa_not_mean,
            round(cgpa_dep.median(), 2), round(cgpa_not.median(), 2),
            round(cgpa_dep.std(), 2), round(cgpa_not.std(), 2),
            round(df["CGPA"].min(), 2), round(df["CGPA"].max(), 2),
            round(cgpa_r, 4), round(cgpa_p, 4),
            sig_label(cgpa_p),
        ],
    })
    st.dataframe(cgpa_stats, hide_index=True, use_container_width=True)

    st.subheader("Key Insights")
    cgpa_diff = round(abs(cgpa_dep_mean - cgpa_not_mean), 2)
    cgpa_r2 = round(cgpa_r ** 2 * 100, 2)
    cgpa_outliers = iqr_outlier_count(df["CGPA"])
    st.markdown(
        f"- Depressed students average a CGPA of **{cgpa_dep_mean}** vs "
        f"**{cgpa_not_mean}** for not-depressed (difference: **{cgpa_diff}**).\n"
        f"- Correlation: r = **{round(cgpa_r, 4)}**, p = **{round(cgpa_p, 4)}** → "
        f"{sig_label(cgpa_p).lower()}.\n"
        f"- CGPA explains **{cgpa_r2}%** of depression variance (r²).\n"
        f"- There are **{cgpa_outliers}** outliers in CGPA (IQR rule).\n"
        f"- Overall CGPA ranges from **{round(df['CGPA'].min(), 2)}** to "
        f"**{round(df['CGPA'].max(), 2)}**."
    )
    render_limitations(df, "CGPA", cgpa_r, cgpa_p)

    st.markdown("---")

    # ── Correlation Heatmap ───────────────────────────────────────────────
    st.subheader("Correlation Heatmap (Numeric Features)")
    num_all = ["Age", "Academic Pressure", "CGPA", "Study Satisfaction",
               "Sleep Duration", "Study Hours", "Financial Stress", "Depression"]
    corr = df[num_all].corr()
    fig_corr = px.imshow(
        corr,
        text_auto=".2f",
        color_continuous_scale="RdBu",
        zmin=-1, zmax=1,
        title="Pearson Correlation Matrix (Numeric Features + Depression)",
        aspect="auto",
    )
    st.plotly_chart(fig_corr, width='stretch')

    # Caption
    dep_corr_row = corr["Depression"].drop("Depression").abs().sort_values(ascending=False)
    top_corr_feat = dep_corr_row.index[0]
    top_corr_val = round(corr["Depression"][top_corr_feat], 4)
    st.caption(
        "This heatmap shows Pearson correlations between all numeric features and depression. "
        f"The numeric feature most correlated with depression is "
        f"**{top_corr_feat}** (r = {top_corr_val})."
    )

    # Statistics table
    dep_corr_df = corr["Depression"].drop("Depression").reset_index()
    dep_corr_df.columns = ["Feature", "Pearson r with Depression"]
    dep_corr_df["Pearson r with Depression"] = dep_corr_df["Pearson r with Depression"].round(4)
    dep_corr_df["r² (%)"] = (dep_corr_df["Pearson r with Depression"] ** 2 * 100).round(2)
    dep_corr_df = dep_corr_df.sort_values("Pearson r with Depression", key=abs, ascending=False)
    st.dataframe(dep_corr_df, hide_index=True, use_container_width=True)

    # Key Insights
    st.subheader("Key Insights")
    st.markdown(
        f"- The strongest numeric correlation with depression is **{top_corr_feat}** "
        f"(r = **{top_corr_val}**).\n"
        f"- **{int((dep_corr_row > 0.1).sum())}** features have |r| > 0.1 with depression.\n"
        f"- The highest inter-feature correlation (excluding depression) is "
        f"**{round(corr.drop('Depression', axis=0).drop('Depression', axis=1).abs().unstack().nlargest(2).iloc[-1], 4)}**.\n"
        f"- Pearson r is sensitive to outliers and assumes linear relationships.\n"
        f"- All correlations are descriptive — none imply causation."
    )

    lim_corrmap = pd.DataFrame([
        ["Pearson assumes linearity", "Non-linear effects are missed", "Medium"],
        ["Outlier sensitivity", f"{iqr_outlier_count(df['Academic Pressure'])} outliers in Academic Pressure", "Medium"],
        ["Correlation ≠ causation", f"Highest r with Depression = {top_corr_val}", "High"],
        ["Sample size", f"{n_filtered:,} students", "Low" if n_filtered > 500 else "High"],
        ["Binary Depression column", "Pearson r is less appropriate for binary targets", "Medium"],
    ], columns=["Limitation", "Numerical Evidence", "Impact"])
    with st.expander("⚠️ Limitations for this chart"):
        st.table(lim_corrmap)

    st.markdown("---")

    # ── Box Plots ─────────────────────────────────────────────────────────
    st.subheader("Box Plots by Depression Status")
    box_cols = ["Age", "Academic Pressure", "CGPA", "Study Satisfaction",
                "Sleep Duration", "Study Hours", "Financial Stress"]
    df_box = df.copy()
    df_box["Depression Label"] = df_box["Depression"].map({1: "Depressed", 0: "Not Depressed"})

    for col in box_cols:
        fig_bp = px.box(
            df_box,
            x="Depression Label",
            y=col,
            color="Depression Label",
            title=f"Box Plot: {col} by Depression Status",
            labels={col: col, "Depression Label": "Status"},
            color_discrete_map={"Depressed": PALETTE["depressed"], "Not Depressed": PALETTE["not_depressed"]},
        )
        fig_bp.update_layout(showlegend=False)
        st.plotly_chart(fig_bp, width='stretch')

        # Caption
        d_med = round(df[df["Depression"] == 1][col].median(), 2)
        nd_med = round(df[df["Depression"] == 0][col].median(), 2)
        st.caption(
            f"This box plot shows the spread of **{col}** for depressed vs not-depressed students. "
            f"The median for depressed students is **{d_med}** vs **{nd_med}** for not-depressed."
        )

        # Statistics table
        dep_s = df[df["Depression"] == 1][col]
        not_s = df[df["Depression"] == 0][col]
        bp_r, bp_p = pointbiserialr(df["Depression"], df[col])
        bp_stats = pd.DataFrame({
            "Metric": ["Count", "Mean", "Median", "Std Dev", "Min", "Max",
                       "Point-biserial r", "p-value", "Significance"],
            "Depressed": [int(dep_s.count()), round(dep_s.mean(), 2), d_med,
                          round(dep_s.std(), 2), round(dep_s.min(), 2), round(dep_s.max(), 2),
                          round(bp_r, 4), round(bp_p, 4), sig_label(bp_p)],
            "Not Depressed": [int(not_s.count()), round(not_s.mean(), 2), nd_med,
                              round(not_s.std(), 2), round(not_s.min(), 2), round(not_s.max(), 2),
                              "—", "—", "—"],
        })
        st.dataframe(bp_stats, hide_index=True, use_container_width=True)

        # Key Insights
        st.subheader("Key Insights")
        med_diff = round(abs(d_med - nd_med), 2)
        col_outliers = iqr_outlier_count(df[col])
        col_r2 = round(bp_r ** 2 * 100, 2)
        st.markdown(
            f"- Median **{col}** for depressed students (**{d_med}**) differs from "
            f"not-depressed (**{nd_med}**) by **{med_diff}** units.\n"
            f"- Correlation: r = **{round(bp_r, 4)}**, p = **{round(bp_p, 4)}** → "
            f"{sig_label(bp_p).lower()}.\n"
            f"- {col} explains **{col_r2}%** of depression variance (r²).\n"
            f"- There are **{col_outliers}** outliers in '{col}' (IQR rule).\n"
            f"- Box width reflects data spread; a wider box means more variability in that group."
        )
        render_limitations(df, col, bp_r, bp_p)
        st.markdown("---")

# ============================================================
# TAB 4 – SIMULATED FEATURES
# ============================================================
with tab4:
    st.error(
        "⚠️ **SIMULATED DATA WARNING**  \n"
        "The three features shown in this tab — **Social Media Hours Per Day**, "
        "**Content Watched**, and **Social Activity Level** — are **SIMULATED** and "
        "do **not** reflect real survey responses.  \n"
        "Any patterns observed here **are not genuine findings** and must not be used "
        "for clinical, policy, or academic conclusions."
    )

    st.subheader("Simulated Social Media & Activity Features vs Depression")

    df_sim = df.copy()
    df_sim["Depression Label"] = df_sim["Depression"].map({1: "Depressed", 0: "Not Depressed"})

    # ── Violin: Social Media Hours Per Day ───────────────────────────────
    fig_violin = px.violin(
        df_sim,
        x="Depression Label",
        y="Social Media Hours Per Day",
        color="Depression Label",
        box=True,
        points=False,
        title="[SIMULATED] Social Media Hours Per Day by Depression Status",
        labels={"Depression Label": "Status"},
        color_discrete_map={"Depressed": PALETTE["depressed"], "Not Depressed": PALETTE["not_depressed"]},
    )
    fig_violin.update_layout(showlegend=False)
    st.plotly_chart(fig_violin, width='stretch')

    sm_dep = df[df["Depression"] == 1]["Social Media Hours Per Day"]
    sm_not = df[df["Depression"] == 0]["Social Media Hours Per Day"]
    sm_r, sm_p = pointbiserialr(df["Depression"], df["Social Media Hours Per Day"])

    st.caption(
        "⚠️ SIMULATED DATA. This violin plot shows the distribution of daily social media hours "
        "split by depression status. Because the data is simulated, any apparent difference "
        f"(depressed mean: **{round(sm_dep.mean(), 2)}** hrs vs "
        f"not-depressed: **{round(sm_not.mean(), 2)}** hrs) is **not a real finding**."
    )

    sm_stats = pd.DataFrame({
        "Metric": ["Count (depressed)", "Count (not depressed)",
                   "Mean (depressed)", "Mean (not depressed)",
                   "Median (depressed)", "Median (not depressed)",
                   "Std Dev (depressed)", "Std Dev (not depressed)",
                   "Point-biserial r", "p-value", "Significance"],
        "Value": [
            int(sm_dep.count()), int(sm_not.count()),
            round(sm_dep.mean(), 2), round(sm_not.mean(), 2),
            round(sm_dep.median(), 2), round(sm_not.median(), 2),
            round(sm_dep.std(), 2), round(sm_not.std(), 2),
            round(sm_r, 4), round(sm_p, 4),
            sig_label(sm_p),
        ],
    })
    st.dataframe(sm_stats, hide_index=True, use_container_width=True)

    st.subheader("Key Insights (⚠️ Simulated — not real findings)")
    sm_diff = round(abs(sm_dep.mean() - sm_not.mean()), 2)
    st.markdown(
        f"- Mean social media usage: **{round(sm_dep.mean(), 2)} hrs/day** (depressed) vs "
        f"**{round(sm_not.mean(), 2)} hrs/day** (not depressed) — difference of **{sm_diff} hrs**.\n"
        f"- Correlation: r = **{round(sm_r, 4)}**, p = **{round(sm_p, 4)}** → "
        f"{sig_label(sm_p).lower()}.\n"
        f"- r² = **{round(sm_r**2*100, 2)}%** variance explained — close to zero as expected for simulated data.\n"
        f"- IQR outliers in this column: **{iqr_outlier_count(df['Social Media Hours Per Day'])}**.\n"
        f"- ⚠️ These numbers are from simulated data and carry **no scientific meaning**."
    )

    lim_violin = pd.DataFrame([
        ["SIMULATED DATA", "This column was artificially generated", "Critical — no real finding possible"],
        ["No real variance", f"r² = {round(sm_r**2*100, 2)}% — near-zero", "High"],
        ["Correlation ≠ causation", f"r = {round(sm_r, 4)}", "High"],
        ["Self-report (hypothetical)", "Even real data would have recall bias", "High"],
        ["No external validation", "Cannot be compared to real studies", "Critical"],
    ], columns=["Limitation", "Numerical Evidence", "Impact"])
    with st.expander("⚠️ Limitations for this chart"):
        st.table(lim_violin)

    st.markdown("---")

    col_a, col_b = st.columns(2)

    # ── Content Watched ───────────────────────────────────────────────────
    with col_a:
        cw = df.groupby("Content Watched")["Depression"].mean().mul(100).reset_index()
        cw.columns = ["Content Watched", "Depression Rate (%)"]
        cw = cw.sort_values("Depression Rate (%)", ascending=False)
        fig_cw = px.bar(
            cw,
            x="Content Watched",
            y="Depression Rate (%)",
            title="[SIMULATED] Depression Rate by Content Watched",
            color="Depression Rate (%)",
            color_continuous_scale="Oranges",
        )
        fig_cw.update_coloraxes(showscale=False)
        fig_cw.update_layout(yaxis_range=[0, 100])
        st.plotly_chart(fig_cw, width='stretch')

        cw_top = cw.iloc[0]
        cw_bot = cw.iloc[-1]
        st.caption(
            "⚠️ SIMULATED DATA. Depression rates across content categories are shown here. "
            f"The highest rate is **{round(cw_top['Depression Rate (%)'], 1)}%** "
            f"({cw_top['Content Watched']}) — this is **not a real pattern**."
        )

        cw_counts = df.groupby("Content Watched")["Depression"].count()
        cw_stats = cw.copy()
        cw_stats["Count"] = cw_stats["Content Watched"].map(cw_counts)
        cw_stats["Depression Rate (%)"] = cw_stats["Depression Rate (%)"].round(2)
        st.dataframe(cw_stats, hide_index=True, use_container_width=True)

        st.subheader("Key Insights (⚠️ Simulated)")
        cw_range = round(cw_top["Depression Rate (%)"] - cw_bot["Depression Rate (%)"], 2)
        st.markdown(
            f"- Highest simulated depression rate: **{round(cw_top['Depression Rate (%)'], 1)}%** "
            f"({cw_top['Content Watched']}).\n"
            f"- Lowest: **{round(cw_bot['Depression Rate (%)'], 1)}%** ({cw_bot['Content Watched']}).\n"
            f"- Range across categories: **{cw_range} pp** — near-random, as expected.\n"
            f"- Smallest content group: "
            f"**{cw_counts.idxmin()}** ({int(cw_counts.min())} students).\n"
            f"- ⚠️ No conclusions should be drawn from this chart."
        )

        lim_cw = pd.DataFrame([
            ["SIMULATED DATA", "Content Watched was artificially generated", "Critical"],
            ["Small groups", f"Smallest: {int(cw_counts.min())} students", "High"],
            ["Near-random differences", f"Range = {cw_range} pp", "High"],
            ["No real variance", "Any pattern is artifactual", "Critical"],
            ["Correlation ≠ causation", "Descriptive rates only", "High"],
        ], columns=["Limitation", "Numerical Evidence", "Impact"])
        with st.expander("⚠️ Limitations for this chart"):
            st.table(lim_cw)

    # ── Social Activity Level ─────────────────────────────────────────────
    with col_b:
        sal = df.groupby("Social Activity Level")["Depression"].mean().mul(100).reset_index()
        sal.columns = ["Social Activity Level", "Depression Rate (%)"]
        sal_order = ["Low", "Moderate", "High"]
        sal["Social Activity Level"] = pd.Categorical(sal["Social Activity Level"],
                                                       categories=sal_order, ordered=True)
        sal = sal.sort_values("Social Activity Level")
        fig_sal = px.bar(
            sal,
            x="Social Activity Level",
            y="Depression Rate (%)",
            title="[SIMULATED] Depression Rate by Social Activity Level",
            color="Depression Rate (%)",
            color_continuous_scale="Oranges",
        )
        fig_sal.update_coloraxes(showscale=False)
        fig_sal.update_layout(yaxis_range=[0, 100])
        st.plotly_chart(fig_sal, width='stretch')

        sal_low = round(sal.loc[sal["Social Activity Level"] == "Low", "Depression Rate (%)"].values[0], 2) if "Low" in sal["Social Activity Level"].values else float("nan")
        sal_high = round(sal.loc[sal["Social Activity Level"] == "High", "Depression Rate (%)"].values[0], 2) if "High" in sal["Social Activity Level"].values else float("nan")
        st.caption(
            "⚠️ SIMULATED DATA. This chart compares depression rates across Low, Moderate, and High "
            "social activity levels. Because the data is simulated, any apparent pattern "
            f"(Low: **{sal_low}%**, High: **{sal_high}%**) is **not a real finding**."
        )

        sal_counts = df.groupby("Social Activity Level")["Depression"].count()
        sal_stats = sal.copy()
        sal_stats["Count"] = sal_stats["Social Activity Level"].map(sal_counts)
        sal_stats["Depression Rate (%)"] = sal_stats["Depression Rate (%)"].round(2)
        sal_stats["Social Activity Level"] = sal_stats["Social Activity Level"].astype(str)
        st.dataframe(sal_stats, hide_index=True, use_container_width=True)

        st.subheader("Key Insights (⚠️ Simulated)")
        sal_range = round(sal["Depression Rate (%)"].max() - sal["Depression Rate (%)"].min(), 2)
        st.markdown(
            f"- Low social activity: **{sal_low}%** depression rate; "
            f"High: **{sal_high}%** — difference of **{sal_range} pp**.\n"
            f"- Smallest group: **{sal_counts.idxmin()}** ({int(sal_counts.min())} students).\n"
            f"- Largest group: **{sal_counts.idxmax()}** ({int(sal_counts.max())} students).\n"
            f"- The near-flat pattern across levels confirms the data is simulated.\n"
            f"- ⚠️ No conclusions should be drawn from this chart."
        )

        lim_sal = pd.DataFrame([
            ["SIMULATED DATA", "Social Activity Level was artificially generated", "Critical"],
            ["Small groups", f"Smallest: {int(sal_counts.min())} students", "High"],
            ["Near-flat differences", f"Range = {sal_range} pp", "High"],
            ["No real variance", "Any pattern is artifactual", "Critical"],
            ["Correlation ≠ causation", "Descriptive rates only", "High"],
        ], columns=["Limitation", "Numerical Evidence", "Impact"])
        with st.expander("⚠️ Limitations for this chart"):
            st.table(lim_sal)

    st.info(
        "As expected for simulated data, the differences across categories are small and "
        "near-random. No meaningful conclusions should be drawn from these charts."
    )

# ============================================================
# TAB 5 – INSIGHTS & LIMITATIONS
# ============================================================
with tab5:
    st.subheader("Top 10 Key Findings")
    st.caption(
        "All findings below are drawn from live data with the current sidebar filters applied. "
        "Numbers update automatically when filters change."
    )

    # Recompute live stats for findings
    sui_rate_yes = round(df[df["Have you ever had suicidal thoughts ?"] == "Yes"]["Depression"].mean() * 100, 2)
    sui_rate_no = round(df[df["Have you ever had suicidal thoughts ?"] == "No"]["Depression"].mean() * 100, 2)
    live_ap_r, live_ap_p = pointbiserialr(df["Depression"], df["Academic Pressure"])
    live_sl_r, live_sl_p = pointbiserialr(df["Depression"], df["Sleep Duration"])
    live_fs_r, live_fs_p = pointbiserialr(df["Depression"], df["Financial Stress"])
    live_ss_r, live_ss_p = pointbiserialr(df["Depression"], df["Study Satisfaction"])
    fh_yes_rate = round(df[df["Family History of Mental Illness"] == "Yes"]["Depression"].mean() * 100, 2)
    fh_no_rate = round(df[df["Family History of Mental Illness"] == "No"]["Depression"].mean() * 100, 2)
    live_gender_v = cramers_v(df["Gender"], df["Depression"])
    live_city_v = cramers_v(df["City"], df["Depression"])
    live_degree_v = cramers_v(df["Degree"], df["Depression"])
    live_sui_v = cramers_v(df["Have you ever had suicidal thoughts ?"], df["Depression"])
    age31_rate = round(df[df["Age Group"] == "31+"]["Depression"].mean() * 100, 2) if "31+" in df["Age Group"].values else float("nan")
    age1822_rate = round(df[df["Age Group"] == "18–22"]["Depression"].mean() * 100, 2) if "18–22" in df["Age Group"].values else float("nan")

    findings = [
        ("Suicidal thoughts is the strongest predictor",
         f"Cramer's V = {round(live_sui_v, 4)}. Students who reported suicidal thoughts "
         f"have a depression rate of **{sui_rate_yes}%** vs **{sui_rate_no}%** for those who didn't."),
        ("Academic Pressure is the top numeric risk factor",
         f"Point-biserial r = {round(live_ap_r, 4)} (p = {round(live_ap_p, 4)}, {sig_label(live_ap_p)}). "
         f"Depression rates climb sharply from pressure level 1 to 5."),
        ("Sleep Duration is inversely linked to depression",
         f"r = {round(live_sl_r, 4)} (p = {round(live_sl_p, 4)}, {sig_label(live_sl_p)}). "
         f"Fewer hours of sleep is associated with higher depression rates."),
        ("Financial Stress shows a dose-response pattern",
         f"r = {round(live_fs_r, 4)} (p = {round(live_fs_p, 4)}, {sig_label(live_fs_p)}). "
         f"Each step increase in financial stress corresponds to higher depression rates."),
        ("Study Satisfaction is inversely associated with depression",
         f"r = {round(live_ss_r, 4)} (p = {round(live_ss_p, 4)}, {sig_label(live_ss_p)}). "
         f"Higher satisfaction is associated with lower depression rates."),
        ("Family History of Mental Illness roughly doubles the risk",
         f"Students with family history: **{fh_yes_rate}%** depression rate vs **{fh_no_rate}%** without. "
         f"Cramer's V = {round(live_degree_v, 4)} for Degree; Family History Cramer's V = {round(cramers_v(df['Family History of Mental Illness'], df['Depression']), 4)}."),
        ("Age group 31+ shows elevated depression rates",
         f"Age group 31+: **{age31_rate}%** vs 18–22: **{age1822_rate}%** depression rate."),
        ("Gender differences are present but modest",
         f"Cramer's V for Gender = {round(live_gender_v, 4)}. "
         f"Female students show slightly higher depression rates than male students."),
        ("City and Degree show weak associations",
         f"Cramer's V = {round(live_city_v, 4)} for City; {round(live_degree_v, 4)} for Degree. "
         f"No single city or degree programme dominates depression rates."),
        ("Simulated features show near-random patterns",
         "Social Media Hours Per Day, Content Watched, and Social Activity Level are SIMULATED. "
         "No meaningful conclusions should be drawn from those columns."),
    ]

    for i, (title, detail) in enumerate(findings, 1):
        with st.expander(f"{i}. {title}"):
            st.markdown(detail)

    # ── Key Statistics Summary ────────────────────────────────────────────
    st.markdown("---")
    st.subheader("📊 Key Statistics Summary")

    # Helper: format p-value for display
    def fmt_p(p: float) -> str:
        """Return '< 0.001' for very small p-values, else 4 decimal places."""
        return "< 0.001" if p < 0.001 else f"{p:.4f}"

    # Helper: Cramer's V strength label
    def cv_strength(v: float) -> str:
        if v >= 0.5:
            return "Strong"
        elif v >= 0.3:
            return "Moderate"
        elif v >= 0.1:
            return "Weak"
        return "Negligible"

    # Helper: |r| strength label
    def r_strength(r: float) -> str:
        a = abs(r)
        if a >= 0.5:
            return "Strong"
        elif a >= 0.3:
            return "Moderate"
        elif a >= 0.1:
            return "Weak"
        return "Very weak"

    # Helper: get chi2 p-value for a categorical column vs Depression
    def chi2_p(col: str) -> float:
        """Return p-value from chi-squared test of col vs Depression."""
        ct = pd.crosstab(df[col], df["Depression"])
        if ct.size == 0 or ct.shape[0] < 2:
            return float("nan")
        _, p, _, _ = chi2_contingency(ct)
        return p

    # Reuse live stats already computed above; derive a few extras
    live_fh_v = cramers_v(df["Family History of Mental Illness"], df["Depression"])
    sui_p = chi2_p("Have you ever had suicidal thoughts ?")
    fh_p = chi2_p("Family History of Mental Illness")
    gender_p = chi2_p("Gender")
    city_p = chi2_p("City")
    degree_p = chi2_p("Degree")

    # Age-group depression-rate difference (31+ vs 18–22)
    age_dep_rate_diff = (
        round(age31_rate - age1822_rate, 2)
        if not (isinstance(age31_rate, float) and isinstance(age1822_rate, float) and
                (age31_rate != age31_rate or age1822_rate != age1822_rate))
        else float("nan")
    )

    if n_filtered > 0:
        stats_rows = [
            {
                "Factor": "Suicidal thoughts",
                "Measure": "Cramer's V",
                "Value": round(live_sui_v, 4),
                "p-value": fmt_p(sui_p),
                "Strength": cv_strength(live_sui_v),
                "Meaning": f"Students who reported suicidal thoughts have {sui_rate_yes}% vs {sui_rate_no}% depression rate.",
            },
            {
                "Factor": "Academic Pressure",
                "Measure": "Point-biserial r",
                "Value": round(live_ap_r, 4),
                "p-value": fmt_p(live_ap_p),
                "Strength": r_strength(live_ap_r),
                "Meaning": "Higher academic pressure is associated with higher depression rates.",
            },
            {
                "Factor": "Sleep Duration",
                "Measure": "Point-biserial r",
                "Value": round(live_sl_r, 4),
                "p-value": fmt_p(live_sl_p),
                "Strength": r_strength(live_sl_r),
                "Meaning": "Less sleep is associated with higher depression rates.",
            },
            {
                "Factor": "Financial Stress",
                "Measure": "Point-biserial r",
                "Value": round(live_fs_r, 4),
                "p-value": fmt_p(live_fs_p),
                "Strength": r_strength(live_fs_r),
                "Meaning": "Each step increase in financial stress corresponds to higher depression rates.",
            },
            {
                "Factor": "Study Satisfaction",
                "Measure": "Point-biserial r",
                "Value": round(live_ss_r, 4),
                "p-value": fmt_p(live_ss_p),
                "Strength": r_strength(live_ss_r),
                "Meaning": "Higher study satisfaction is associated with lower depression rates.",
            },
            {
                "Factor": "Family History",
                "Measure": "Cramer's V",
                "Value": round(live_fh_v, 4),
                "p-value": fmt_p(fh_p),
                "Strength": cv_strength(live_fh_v),
                "Meaning": f"Students with family history have {fh_yes_rate}% vs {fh_no_rate}% depression rate.",
            },
            {
                "Factor": "Age group",
                "Measure": "Depression rate %",
                "Value": f"31+: {age31_rate}% | 18–22: {age1822_rate}%",
                "p-value": "—",
                "Strength": "—",
                "Meaning": "The 31+ age group shows the highest depression rate among all age bands.",
            },
            {
                "Factor": "Gender",
                "Measure": "Cramer's V",
                "Value": round(live_gender_v, 4),
                "p-value": fmt_p(gender_p),
                "Strength": cv_strength(live_gender_v),
                "Meaning": "Gender differences exist but are modest.",
            },
            {
                "Factor": "City",
                "Measure": "Cramer's V",
                "Value": round(live_city_v, 4),
                "p-value": fmt_p(city_p),
                "Strength": cv_strength(live_city_v),
                "Meaning": "No single city dominates depression rates; association is weak.",
            },
            {
                "Factor": "Degree",
                "Measure": "Cramer's V",
                "Value": round(live_degree_v, 4),
                "p-value": fmt_p(degree_p),
                "Strength": cv_strength(live_degree_v),
                "Meaning": "No single degree programme strongly predicts depression.",
            },
        ]

        stats_summary_df = pd.DataFrame(stats_rows)
        st.dataframe(stats_summary_df, hide_index=True, use_container_width=True)
        st.caption(
            "Each row summarises the statistical relationship between one factor and depression. "
            "Values and p-values update automatically when sidebar filters change."
        )

        # ── Formula reference table ───────────────────────────────────────
        st.markdown("**Formula Reference**")
        formula_df = pd.DataFrame([
            {
                "Measure": "Depression rate %",
                "Formula": "(depressed / total in group) × 100",
                "Why it is used": "Shows what proportion of a subgroup is classified as depressed.",
                "Range": "0 to 100",
            },
            {
                "Measure": "Cramer's V",
                "Formula": "√( χ² / (n × (k − 1)) )",
                "Why it is used": "Measures association between two categorical variables; comparable across table sizes.",
                "Range": "0 to 1",
            },
            {
                "Measure": "Point-biserial r",
                "Formula": "((M₁ − M₀) / s) × √(p × q)",
                "Why it is used": "Measures the linear association between a continuous variable and a binary outcome.",
                "Range": "−1 to +1",
            },
            {
                "Measure": "p-value",
                "Formula": "P(result ≥ observed | H₀ is true)",
                "Why it is used": "Estimates the chance the result is due to random luck; below 0.05 is considered significant.",
                "Range": "0 to 1",
            },
        ])
        st.dataframe(formula_df, hide_index=True, use_container_width=True)
        st.caption(
            "These are the three measures used across the dashboard — refer here if a column label is unfamiliar."
        )

    st.markdown("---")
    st.subheader("Limitations")

    limitations = [
        ("Simulated features",
         "`Social Media Hours Per Day`, `Content Watched`, and `Social Activity Level` are "
         "**SIMULATED** and must not be used for clinical or policy conclusions."),
        ("Self-report bias",
         "Features such as Academic Pressure, Study Satisfaction, and Suicidal Thoughts rely "
         "on student self-reporting, which may be subject to social desirability bias."),
        ("Cross-sectional data — no causation",
         "Causal direction cannot be inferred — e.g., does poor sleep cause depression, or "
         "does depression cause poor sleep?"),
        ("No clinical validation",
         "The `Depression` label is not based on a validated clinical instrument (e.g., PHQ-9). "
         "Results are descriptive only."),
        ("City column quality issues",
         "Several City values appear to be personal names (e.g., 'Gaurav', 'Harsh', 'Nalini', "
         "'Saanvi'), suggesting data quality issues in that column."),
    ]

    for title, detail in limitations:
        with st.expander(f"⚠️ {title}"):
            st.markdown(detail)

    st.markdown("---")

    # ── Overall Summary Table ─────────────────────────────────────────────
    st.subheader("📋 Overall Summary Table")
    st.caption(
        "A single-glance overview of the key metrics for the current filtered dataset. "
        "All numbers update when sidebar filters change."
    )

    total_live = len(df)
    dep_live = round(df["Depression"].mean() * 100, 2)
    imb_live = class_imbalance_ratio(df["Depression"])
    missing_live = int(df.isnull().sum().sum())
    missing_pct_live = round(missing_live / (total_live * len(df.columns)) * 100, 2)
    top_assoc_live = assoc_df.iloc[-1]["Feature"]
    top_assoc_val_live = round(assoc_df.iloc[-1]["Association"], 4)

    summary_data = pd.DataFrame({
        "Metric": [
            "Total students (after filters)",
            "Overall depression rate (%)",
            "Class imbalance ratio (maj:min)",
            "Total missing values",
            "Missing values (%)",
            "Avg Academic Pressure (/ 5)",
            "Avg Sleep Duration (hrs)",
            "Avg Financial Stress (/ 5)",
            "% with suicidal thoughts",
            "% with family history",
            "Strongest predictor",
            "Strongest association score",
            "Point-biserial r — Academic Pressure",
            "Point-biserial r — Sleep Duration",
            "Point-biserial r — Financial Stress",
            "Cramer's V — Suicidal Thoughts",
        ],
        "Value": [
            f"{total_live:,}",
            f"{dep_live}%",
            f"{imb_live}:1",
            missing_live,
            f"{missing_pct_live}%",
            round(df["Academic Pressure"].mean(), 2),
            round(df["Sleep Duration"].mean(), 2),
            round(df["Financial Stress"].mean(), 2),
            f"{round((df['Have you ever had suicidal thoughts ?'] == 'Yes').mean() * 100, 2)}%",
            f"{round((df['Family History of Mental Illness'] == 'Yes').mean() * 100, 2)}%",
            top_assoc_live,
            top_assoc_val_live,
            round(live_ap_r, 4),
            round(live_sl_r, 4),
            round(live_fs_r, 4),
            round(live_sui_v, 4),
        ],
        "Interpretation": [
            "Rows included with current sidebar filters",
            "Proportion of depressed students; >50% is majority class",
            "Ratio > 1.5 may bias models toward majority class",
            "0 = clean; >0 = imputation may be needed",
            "% of all cells that are missing",
            "1 = no pressure, 5 = extreme pressure",
            "Typical sleep duration in hours",
            "1 = no stress, 5 = extreme stress",
            "High % raises self-report bias concern",
            "Genetic/environmental context",
            "Highest association metric with Depression",
            "Cramer's V or |rank-biserial r| value",
            f"Positive = more pressure → more depression; {sig_label(live_ap_p)}",
            f"Negative = more sleep → less depression; {sig_label(live_sl_p)}",
            f"Positive = more stress → more depression; {sig_label(live_fs_p)}",
            "0–0.1 weak, 0.1–0.3 moderate, >0.3 strong",
        ],
    })
    st.dataframe(summary_data, hide_index=True, use_container_width=True)

# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#888;font-size:0.85em;'>"
    "Academic use only. Not a clinical or diagnostic tool. "
    "Dataset contains simulated features (Social Media Hours Per Day, Content Watched, Social Activity Level)."
    "</div>",
    unsafe_allow_html=True,
)
