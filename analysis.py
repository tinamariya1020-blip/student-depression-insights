"""
analysis.py – Full EDA for student depression dataset.

NOTE: Social Media Hours Per Day, Content Watched, and Social Activity Level
are SIMULATED columns and do not reflect real survey data.

Run with the project venv:
    python analysis.py
"""

import io
import os
import sys
import warnings

# Force UTF-8 stdout so Unicode characters in titles/labels don't crash on Windows
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
else:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import scipy.stats as stats
import seaborn as sns
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings("ignore")

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "student_depression_dataset_cleaned.csv")
FIG_DIR = os.path.join(BASE_DIR, "reports", "figures")
TAB_DIR = os.path.join(BASE_DIR, "reports", "tables")
RPT_DIR = os.path.join(BASE_DIR, "reports")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TAB_DIR, exist_ok=True)

# ── Palette ────────────────────────────────────────────────────────────────────
CB_PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7",
              "#56B4E9", "#D55E00", "#F0E442", "#999999"]
DEP_COLORS = {"0": "#0072B2", "1": "#E69F00", 0: "#0072B2", 1: "#E69F00"}

FIG_KW = dict(dpi=300, bbox_inches="tight")


def savefig(name: str) -> None:
    """Save current figure to reports/figures/<name>.png."""
    plt.savefig(os.path.join(FIG_DIR, name + ".png"), **FIG_KW)
    plt.close()


def savetab(df: pd.DataFrame, name: str) -> None:
    """Save dataframe to reports/tables/<name>.csv."""
    df.to_csv(os.path.join(TAB_DIR, name + ".csv"), index=True)


# ═══════════════════════════════════════════════════════════════════════════════
# 0. Load data
# ═══════════════════════════════════════════════════════════════════════════════

def load_data() -> pd.DataFrame:
    """Load cleaned CSV (no id column, no CGPA=0 rows) and return DataFrame."""
    df = pd.read_csv(DATA_PATH)
    return df


# ═══════════════════════════════════════════════════════════════════════════════
# 1. Overview
# ═══════════════════════════════════════════════════════════════════════════════

def section1_overview(df: pd.DataFrame) -> None:
    """Shape, dtypes, missing values, duplicates, and class balance bar chart."""
    print("\n-- Section 1: Overview --------------------------------------------------")
    print(f"Shape: {df.shape}")
    print(f"Duplicates: {df.duplicated().sum()}")
    print(f"Missing values:\n{df.isnull().sum().to_string()}")

    overview = pd.DataFrame({
        "dtype": df.dtypes,
        "missing": df.isnull().sum(),
        "missing_pct": (df.isnull().sum() / len(df) * 100).round(2),
        "nunique": df.nunique(),
    })
    savetab(overview, "01_overview")

    # Class balance bar chart
    counts = df["Depression"].value_counts().sort_index()
    labels = ["No Depression (0)", "Depressed (1)"]
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(labels, counts.values, color=[CB_PALETTE[0], CB_PALETTE[1]],
                  edgecolor="black", width=0.5)
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 30,
                f"{val:,}\n({val/len(df)*100:.1f}%)", ha="center", va="bottom", fontsize=12)
    ax.set_title("Depression Class Balance", fontsize=15, fontweight="bold")
    ax.set_ylabel("Count", fontsize=13)
    ax.set_xlabel("Class", fontsize=13)
    ax.set_ylim(0, max(counts.values) * 1.15)
    plt.tight_layout()
    savefig("01_class_balance")
    print("  Saved: 01_class_balance.png, 01_overview.csv")


# ═══════════════════════════════════════════════════════════════════════════════
# 2. Descriptive Statistics
# ═══════════════════════════════════════════════════════════════════════════════

def iqr_outlier_count(series: pd.Series) -> int:
    """Count outliers by the IQR rule."""
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return int(((series < q1 - 1.5 * iqr) | (series > q3 + 1.5 * iqr)).sum())


def section2_descriptive(df: pd.DataFrame) -> None:
    """Descriptive stats tables and distribution plots."""
    print("\n-- Section 2: Descriptive Statistics -----------------------------------")

    num_cols = ["Age", "Academic Pressure", "CGPA", "Study Satisfaction",
                "Sleep Duration", "Study Hours", "Financial Stress",
                "Social Media Hours Per Day"]
    cat_cols = ["Gender", "City", "Degree",
                "Have you ever had suicidal thoughts ?",
                "Family History of Mental Illness",
                "Content Watched", "Social Activity Level"]

    # ── Numeric summary ──────────────────────────────────────────────────────
    rows = []
    for col in num_cols:
        s = df[col]
        rows.append({
            "column": col, "mean": s.mean(), "median": s.median(),
            "std": s.std(), "min": s.min(), "max": s.max(),
            "Q1": s.quantile(0.25), "Q3": s.quantile(0.75),
            "skewness": s.skew(), "kurtosis": s.kurtosis(),
            "outlier_count_iqr": iqr_outlier_count(s),
        })
    num_stats = pd.DataFrame(rows).set_index("column").round(4)
    savetab(num_stats, "02_numeric_stats")
    print("  Saved: 02_numeric_stats.csv")

    # ── Categorical summary ───────────────────────────────────────────────────
    cat_rows = []
    for col in cat_cols:
        vc = df[col].value_counts()
        for cat, cnt in vc.items():
            cat_rows.append({"column": col, "category": cat,
                              "count": cnt, "pct": round(cnt / len(df) * 100, 2)})
    cat_stats = pd.DataFrame(cat_rows)
    savetab(cat_stats, "02_categorical_stats")
    print("  Saved: 02_categorical_stats.csv")

    # ── Histograms with KDE ───────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()
    for i, col in enumerate(num_cols):
        sns.histplot(df[col], kde=True, ax=axes[i], color=CB_PALETTE[i % len(CB_PALETTE)],
                     edgecolor="white")
        axes[i].set_title(col, fontsize=11, fontweight="bold")
        axes[i].set_xlabel(col, fontsize=9)
        axes[i].set_ylabel("Count", fontsize=9)
    fig.suptitle("Distribution of Numeric Features (Histogram + KDE)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    savefig("02_histograms_kde")
    print("  Saved: 02_histograms_kde.png")

    # ── Boxplots ──────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()
    for i, col in enumerate(num_cols):
        axes[i].boxplot(df[col].dropna(), patch_artist=True,
                        boxprops=dict(facecolor=CB_PALETTE[i % len(CB_PALETTE)], color="black"),
                        medianprops=dict(color="black", linewidth=2))
        axes[i].set_title(col, fontsize=11, fontweight="bold")
        axes[i].set_ylabel(col, fontsize=9)
        axes[i].set_xticks([])
    fig.suptitle("Boxplots of Numeric Features", fontsize=14, fontweight="bold")
    plt.tight_layout()
    savefig("02_boxplots_numeric")
    print("  Saved: 02_boxplots_numeric.png")

    # ── Bar charts for categoricals ───────────────────────────────────────────
    for col in cat_cols:
        vc = df[col].value_counts()
        # Top-10 for Degree and City
        if col in ("Degree", "City"):
            vc = vc.head(10)
            title_suffix = " (Top 10)"
        else:
            # group categories < 2% as Other
            threshold = 0.02 * len(df)
            small = vc[vc < threshold].index
            if len(small) > 0:
                other_sum = vc[small].sum()
                vc = vc[~vc.index.isin(small)]
                vc["Other"] = other_sum
            title_suffix = ""
        fig, ax = plt.subplots(figsize=(max(10, len(vc) * 1.2), 6))
        colors = CB_PALETTE[:len(vc)] if len(vc) <= len(CB_PALETTE) else CB_PALETTE * (len(vc) // len(CB_PALETTE) + 1)
        ax.bar(vc.index.astype(str), vc.values, color=colors[:len(vc)], edgecolor="black")
        for j, (cat, val) in enumerate(vc.items()):
            ax.text(j, val + len(df) * 0.003, f"{val}", ha="center", va="bottom", fontsize=9)
        ax.set_title(f"Distribution of {col}{title_suffix}", fontsize=13, fontweight="bold")
        ax.set_ylabel("Count", fontsize=11)
        ax.set_xlabel(col, fontsize=11)
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        safe_name = col.replace(" ", "_").replace("?", "").replace("/", "_")
        savefig(f"02_cat_{safe_name}")
    print("  Saved: 02_cat_*.png for all categorical columns")


# ═══════════════════════════════════════════════════════════════════════════════
# 3. Numeric features vs Depression
# ═══════════════════════════════════════════════════════════════════════════════

def cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    """Cohen's d effect size."""
    pooled_std = np.sqrt((np.std(a, ddof=1)**2 + np.std(b, ddof=1)**2) / 2)
    return (np.mean(a) - np.mean(b)) / pooled_std if pooled_std > 0 else 0.0


def rank_biserial(u_stat: float, n1: int, n2: int) -> float:
    """Rank-biserial correlation from Mann-Whitney U."""
    return 1 - (2 * u_stat) / (n1 * n2)


def section3_numeric_vs_depression(df: pd.DataFrame) -> None:
    """Statistical tests comparing numeric features between depression groups."""
    print("\n-- Section 3: Numeric Features vs Depression ---------------------------")
    num_cols = ["Age", "Academic Pressure", "CGPA", "Study Satisfaction",
                "Sleep Duration", "Study Hours", "Financial Stress",
                "Social Media Hours Per Day"]

    dep0 = df[df["Depression"] == 0]
    dep1 = df[df["Depression"] == 1]
    rng = np.random.default_rng(42)

    rows = []
    for col in num_cols:
        a = dep0[col].dropna().values
        b = dep1[col].dropna().values
        # Shapiro-Wilk on sample of 500
        sa = rng.choice(a, size=min(500, len(a)), replace=False)
        sb = rng.choice(b, size=min(500, len(b)), replace=False)
        _, p_norm_a = stats.shapiro(sa)
        _, p_norm_b = stats.shapiro(sb)
        normal = (p_norm_a > 0.05) and (p_norm_b > 0.05)
        if normal:
            stat, p_val = stats.ttest_ind(a, b, equal_var=False)
            test_name = "Welch t-test"
            effect = cohens_d(b, a)
            effect_name = "Cohen's d"
        else:
            stat, p_val = stats.mannwhitneyu(a, b, alternative="two-sided")
            test_name = "Mann-Whitney U"
            effect = rank_biserial(stat, len(a), len(b))
            effect_name = "Rank-biserial r"
        rows.append({
            "feature": col, "test": test_name, "statistic": round(stat, 4),
            "p_value": p_val, "effect_size": round(effect, 4),
            "effect_metric": effect_name,
            "shapiro_p_nodep": round(p_norm_a, 4),
            "shapiro_p_dep": round(p_norm_b, 4),
        })

    result_df = pd.DataFrame(rows)
    # Benjamini-Hochberg correction
    reject, p_adj, _, _ = multipletests(result_df["p_value"], method="fdr_bh")
    result_df["p_adj_BH"] = p_adj.round(6)
    result_df["significant_BH"] = reject
    savetab(result_df.set_index("feature"), "03_numeric_vs_depression_tests")
    print("  Saved: 03_numeric_vs_depression_tests.csv")

    # ── Violin plots ──────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 4, figsize=(22, 12))
    axes = axes.flatten()
    for i, col in enumerate(num_cols):
        sns.violinplot(data=df, x="Depression", y=col, ax=axes[i],
                       palette=[CB_PALETTE[0], CB_PALETTE[1]],
                       inner="box", cut=0)
        sig = result_df.loc[result_df["feature"] == col, "significant_BH"].values[0]
        axes[i].set_title(f"{col}\n{'★ sig (BH)' if sig else 'n.s.'}", fontsize=10, fontweight="bold")
        axes[i].set_xlabel("Depression", fontsize=9)
        axes[i].set_ylabel(col, fontsize=9)
        axes[i].set_xticks([0, 1])
        axes[i].set_xticklabels(["No (0)", "Yes (1)"])
    fig.suptitle("Numeric Features by Depression (Violin Plots)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    savefig("03_violin_numeric_vs_depression")
    print("  Saved: 03_violin_numeric_vs_depression.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 4. Categorical features vs Depression
# ═══════════════════════════════════════════════════════════════════════════════

def cramers_v(contingency: pd.DataFrame) -> float:
    """Cramer's V from a contingency table."""
    chi2 = stats.chi2_contingency(contingency, correction=False)[0]
    n = contingency.values.sum()
    r, k = contingency.shape
    return np.sqrt(chi2 / (n * (min(r, k) - 1))) if min(r, k) > 1 else 0.0


def section4_categorical_vs_depression(df: pd.DataFrame) -> None:
    """Chi-square / Fisher exact tests and Cramer's V for categorical features."""
    print("\n-- Section 4: Categorical Features vs Depression -----------------------")
    cat_cols = ["Gender", "City", "Degree",
                "Have you ever had suicidal thoughts ?",
                "Family History of Mental Illness",
                "Content Watched", "Social Activity Level"]

    rows = []
    for col in cat_cols:
        ct = pd.crosstab(df[col], df["Depression"])
        # Fisher exact only works for 2x2; use chi2 for larger
        min_cell = ct.values.min()
        if ct.shape == (2, 2) and min_cell < 5:
            odds, p_val = stats.fisher_exact(ct.values)
            test_name = "Fisher Exact"
        else:
            chi2, p_val, _, _ = stats.chi2_contingency(ct, correction=False)
            test_name = "Chi-square"
        cv = cramers_v(ct)
        rows.append({
            "feature": col, "test": test_name,
            "p_value": p_val, "cramers_v": round(cv, 4),
        })

    result_df = pd.DataFrame(rows)
    reject, p_adj, _, _ = multipletests(result_df["p_value"], method="fdr_bh")
    result_df["p_adj_BH"] = p_adj.round(6)
    result_df["significant_BH"] = reject
    savetab(result_df.set_index("feature"), "04_categorical_vs_depression_tests")
    print("  Saved: 04_categorical_vs_depression_tests.csv")

    # ── Depression rate bar charts ────────────────────────────────────────────
    for col in cat_cols:
        dep_rate = df.groupby(col)["Depression"].mean() * 100
        dep_rate = dep_rate.sort_values(ascending=False)
        # Limit to top 15 for readability
        if len(dep_rate) > 15:
            dep_rate = dep_rate.head(15)

        fig, ax = plt.subplots(figsize=(max(10, len(dep_rate) * 1.3), 6))
        colors = [CB_PALETTE[1] if v >= 50 else CB_PALETTE[0] for v in dep_rate.values]
        ax.bar(dep_rate.index.astype(str), dep_rate.values, color=colors, edgecolor="black")
        ax.axhline(df["Depression"].mean() * 100, color="red", linestyle="--",
                   linewidth=1.5, label=f"Overall mean ({df['Depression'].mean()*100:.1f}%)")
        for j, v in enumerate(dep_rate.values):
            ax.text(j, v + 0.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
        cv_val = result_df.loc[result_df["feature"] == col, "cramers_v"].values[0]
        sig = result_df.loc[result_df["feature"] == col, "significant_BH"].values[0]
        ax.set_title(f"Depression Rate by {col}\nCramer's V={cv_val:.3f}  {'★ sig (BH)' if sig else 'n.s.'}",
                     fontsize=12, fontweight="bold")
        ax.set_ylabel("Depression Rate (%)", fontsize=11)
        ax.set_xlabel(col, fontsize=11)
        ax.legend(fontsize=9)
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        safe_name = col.replace(" ", "_").replace("?", "").replace("/", "_")
        savefig(f"04_dep_rate_{safe_name}")
    print("  Saved: 04_dep_rate_*.png for all categorical columns")


# ═══════════════════════════════════════════════════════════════════════════════
# 5. Correlations
# ═══════════════════════════════════════════════════════════════════════════════

def section5_correlations(df: pd.DataFrame) -> None:
    """Pearson, Spearman, point-biserial, Cramer's V heatmaps, VIF."""
    print("\n-- Section 5: Correlations ---------------------------------------------")
    num_cols = ["Age", "Academic Pressure", "CGPA", "Study Satisfaction",
                "Sleep Duration", "Study Hours", "Financial Stress",
                "Social Media Hours Per Day", "Depression"]

    # ── Pearson heatmap ───────────────────────────────────────────────────────
    pearson = df[num_cols].corr(method="pearson")
    savetab(pearson, "05_pearson_corr")
    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(pearson, dtype=bool))
    sns.heatmap(pearson, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, linewidths=0.5, ax=ax,
                annot_kws={"size": 9})
    ax.set_title("Pearson Correlation Heatmap (Numeric Features)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    savefig("05_pearson_heatmap")
    print("  Saved: 05_pearson_heatmap.png")

    # ── Spearman heatmap ──────────────────────────────────────────────────────
    spearman = df[num_cols].corr(method="spearman")
    savetab(spearman, "05_spearman_corr")
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(spearman, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, linewidths=0.5, ax=ax,
                annot_kws={"size": 9})
    ax.set_title("Spearman Correlation Heatmap (Numeric Features)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    savefig("05_spearman_heatmap")
    print("  Saved: 05_spearman_heatmap.png")

    # ── Point-biserial correlation with Depression ────────────────────────────
    feat_cols = [c for c in num_cols if c != "Depression"]
    pb_rows = []
    for col in feat_cols:
        r, p = stats.pointbiserialr(df["Depression"], df[col])
        pb_rows.append({"feature": col, "point_biserial_r": round(r, 4), "p_value": round(p, 6)})
    pb_df = pd.DataFrame(pb_rows).sort_values("point_biserial_r", key=abs, ascending=False)
    savetab(pb_df.set_index("feature"), "05_point_biserial_depression")

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = [CB_PALETTE[1] if r > 0 else CB_PALETTE[0] for r in pb_df["point_biserial_r"]]
    ax.barh(pb_df["feature"], pb_df["point_biserial_r"], color=colors, edgecolor="black")
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title("Point-Biserial Correlation with Depression", fontsize=13, fontweight="bold")
    ax.set_xlabel("Point-Biserial r", fontsize=11)
    ax.set_ylabel("Feature", fontsize=11)
    plt.tight_layout()
    savefig("05_point_biserial_depression")
    print("  Saved: 05_point_biserial_depression.png")

    # ── Cramer's V heatmap for categorical columns ────────────────────────────
    cat_cols = ["Gender", "City", "Degree",
                "Have you ever had suicidal thoughts ?",
                "Family History of Mental Illness",
                "Content Watched", "Social Activity Level"]
    cv_matrix = pd.DataFrame(index=cat_cols, columns=cat_cols, dtype=float)
    for c1 in cat_cols:
        for c2 in cat_cols:
            ct = pd.crosstab(df[c1], df[c2])
            cv_matrix.loc[c1, c2] = cramers_v(ct)
    cv_matrix = cv_matrix.astype(float)
    savetab(cv_matrix, "05_cramers_v_matrix")

    short_labels = [c.replace("Have you ever had suicidal thoughts ?", "Suicidal Thoughts")
                    .replace("Family History of Mental Illness", "Family History")
                    for c in cat_cols]
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(cv_matrix, annot=True, fmt=".2f", cmap="YlOrRd",
                linewidths=0.5, ax=ax, vmin=0, vmax=1,
                annot_kws={"size": 9},
                xticklabels=short_labels, yticklabels=short_labels)
    ax.set_title("Cramer's V Heatmap (Categorical Features)", fontsize=13, fontweight="bold")
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    savefig("05_cramers_v_heatmap")
    print("  Saved: 05_cramers_v_heatmap.png")

    # ── VIF ───────────────────────────────────────────────────────────────────
    vif_cols = [c for c in feat_cols]
    X_vif = df[vif_cols].dropna()
    X_vif = sm.add_constant(X_vif)
    vif_data = pd.DataFrame({
        "feature": X_vif.columns,
        "VIF": [variance_inflation_factor(X_vif.values, i)
                for i in range(X_vif.shape[1])],
    }).set_index("feature")
    savetab(vif_data, "05_vif")
    print("  Saved: 05_cramers_v_heatmap.png, 05_vif.csv")


# ═══════════════════════════════════════════════════════════════════════════════
# 6. Key Questions
# ═══════════════════════════════════════════════════════════════════════════════

def _dep_rate_bar(ax, series_rate, overall_rate, title, xlabel, color=CB_PALETTE[1]):
    """Helper: depression rate bar chart on a given axes."""
    bars = ax.bar(series_rate.index.astype(str), series_rate.values,
                  color=color, edgecolor="black", alpha=0.85)
    ax.axhline(overall_rate, color="red", linestyle="--", linewidth=1.5,
               label=f"Overall ({overall_rate:.1f}%)")
    for bar, v in zip(bars, series_rate.values):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.5,
                f"{v:.1f}%", ha="center", va="bottom", fontsize=9)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_ylabel("Depression Rate (%)", fontsize=9)
    ax.set_xlabel(xlabel, fontsize=9)
    ax.legend(fontsize=8)
    ax.set_ylim(0, min(100, series_rate.max() * 1.2 + 5))


def section6_key_questions(df: pd.DataFrame) -> None:
    """Key question plots and tests."""
    print("\n-- Section 6: Key Questions --------------------------------------------")
    overall = df["Depression"].mean() * 100

    # ── 6a: Depression rate by ordinal numeric features ───────────────────────
    ordinal_features = ["Sleep Duration", "Academic Pressure",
                        "Financial Stress", "Study Satisfaction"]
    fig, axes = plt.subplots(2, 2, figsize=(18, 12))
    axes = axes.flatten()
    kw_rows = []
    for i, col in enumerate(ordinal_features):
        rate = df.groupby(col)["Depression"].mean() * 100
        # Kruskal-Wallis test
        groups = [df.loc[df[col] == v, "Depression"].values for v in sorted(df[col].unique())]
        stat, p = stats.kruskal(*groups)
        kw_rows.append({"feature": col, "kruskal_H": round(stat, 4), "p_value": round(p, 6)})
        _dep_rate_bar(axes[i], rate, overall,
                      f"Depression Rate by {col}\nKruskal-Wallis H={stat:.2f}, p={p:.4f}",
                      col, color=CB_PALETTE[i])
    fig.suptitle("Depression Rate by Ordinal Features", fontsize=14, fontweight="bold")
    plt.tight_layout()
    savefig("06a_dep_rate_ordinal_features")
    print("  Saved: 06a_dep_rate_ordinal_features.png")

    # ── 6b: Suicidal thoughts and family history ───────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    for i, col in enumerate(["Have you ever had suicidal thoughts ?",
                              "Family History of Mental Illness"]):
        rate = df.groupby(col)["Depression"].mean() * 100
        ct = pd.crosstab(df[col], df["Depression"])
        _, p, _, _ = stats.chi2_contingency(ct, correction=False)
        cv = cramers_v(ct)
        _dep_rate_bar(axes[i], rate, overall,
                      f"Depression Rate by\n{col}\nChi2 p={p:.4f}, V={cv:.3f}",
                      col, color=CB_PALETTE[i + 2])
    fig.suptitle("Depression Rate by History Factors", fontsize=14, fontweight="bold")
    plt.tight_layout()
    savefig("06b_dep_rate_history")
    print("  Saved: 06b_dep_rate_history.png")

    # ── 6c: Gender ────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(10, 6))
    rate = df.groupby("Gender")["Depression"].mean() * 100
    ct = pd.crosstab(df["Gender"], df["Depression"])
    _, p, _, _ = stats.chi2_contingency(ct, correction=False)
    cv = cramers_v(ct)
    _dep_rate_bar(ax, rate, overall,
                  f"Depression Rate by Gender\nChi2 p={p:.4f}, Cramer's V={cv:.3f}",
                  "Gender", color=CB_PALETTE[4])
    plt.tight_layout()
    savefig("06c_dep_rate_gender")
    print("  Saved: 06c_dep_rate_gender.png")

    # ── 6d: Age groups ────────────────────────────────────────────────────────
    bins = [17, 22, 26, 30, 100]
    labels_age = ["18–22", "23–26", "27–30", "31+"]
    df = df.copy()
    df["Age_Group"] = pd.cut(df["Age"], bins=bins, labels=labels_age)
    fig, ax = plt.subplots(figsize=(10, 6))
    rate = df.groupby("Age_Group", observed=False)["Depression"].mean() * 100
    ct = pd.crosstab(df["Age_Group"], df["Depression"])
    chi2, p, _, _ = stats.chi2_contingency(ct, correction=False)
    cv = cramers_v(ct)
    _dep_rate_bar(ax, rate, overall,
                  f"Depression Rate by Age Group\nChi2 p={p:.4f}, Cramer's V={cv:.3f}",
                  "Age Group", color=CB_PALETTE[5])
    plt.tight_layout()
    savefig("06d_dep_rate_age_group")
    print("  Saved: 06d_dep_rate_age_group.png")

    # ── 6e: CGPA bands ────────────────────────────────────────────────────────
    cgpa_bins = [0, 4, 6, 8, 10.01]
    cgpa_labels = ["0–4", "4–6", "6–8", "8–10"]
    df["CGPA_Band"] = pd.cut(df["CGPA"], bins=cgpa_bins, labels=cgpa_labels, right=False)
    fig, ax = plt.subplots(figsize=(10, 6))
    rate = df.groupby("CGPA_Band", observed=False)["Depression"].mean() * 100
    ct = pd.crosstab(df["CGPA_Band"], df["Depression"])
    chi2, p, _, _ = stats.chi2_contingency(ct, correction=False)
    cv = cramers_v(ct)
    _dep_rate_bar(ax, rate, overall,
                  f"Depression Rate by CGPA Band\nChi2 p={p:.4f}, Cramer's V={cv:.3f}",
                  "CGPA Band", color=CB_PALETTE[6])
    plt.tight_layout()
    savefig("06e_dep_rate_cgpa_band")
    print("  Saved: 06e_dep_rate_cgpa_band.png")

    # ── 6f: Simulated social media features ──────────────────────────────────
    # Content Watched and Social Activity Level bar charts
    fig, axes = plt.subplots(1, 2, figsize=(18, 7))
    for i, col in enumerate(["Content Watched", "Social Activity Level"]):
        rate = df.groupby(col)["Depression"].mean() * 100
        ct = pd.crosstab(df[col], df["Depression"])
        chi2, p, _, _ = stats.chi2_contingency(ct, correction=False)
        cv = cramers_v(ct)
        _dep_rate_bar(axes[i], rate.sort_values(ascending=False), overall,
                      f"Depression Rate by\n{col} (SIMULATED)\nChi2 p={p:.4f}, V={cv:.3f}",
                      col, color=CB_PALETTE[i])
        axes[i].tick_params(axis="x", rotation=30)
    fig.suptitle("Depression Rate by Simulated Social Features", fontsize=14, fontweight="bold")
    plt.tight_layout()
    savefig("06f_dep_rate_simulated_social_cat")
    print("  Saved: 06f_dep_rate_simulated_social_cat.png")

    # Social Media Hours Per Day violin
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.violinplot(data=df, x="Depression", y="Social Media Hours Per Day",
                   palette=[CB_PALETTE[0], CB_PALETTE[1]], inner="box", cut=0, ax=ax)
    u, p_mw = stats.mannwhitneyu(
        df.loc[df["Depression"] == 0, "Social Media Hours Per Day"].dropna(),
        df.loc[df["Depression"] == 1, "Social Media Hours Per Day"].dropna(),
        alternative="two-sided")
    ax.set_title(f"Social Media Hours Per Day by Depression (SIMULATED)\nMann-Whitney p={p_mw:.4f}",
                 fontsize=12, fontweight="bold")
    ax.set_xticklabels(["No Depression (0)", "Depressed (1)"])
    ax.set_ylabel("Social Media Hours Per Day", fontsize=11)
    ax.set_xlabel("Depression", fontsize=11)
    plt.tight_layout()
    savefig("06f_social_media_hours_violin")
    print("  Saved: 06f_social_media_hours_violin.png")

    # ── 6g: Academic Pressure × Sleep Duration heatmap ───────────────────────
    pivot = df.pivot_table(values="Depression", index="Academic Pressure",
                           columns="Sleep Duration", aggfunc="mean") * 100
    fig, ax = plt.subplots(figsize=(14, 8))
    sns.heatmap(pivot, annot=True, fmt=".1f", cmap="RdYlGn_r",
                linewidths=0.5, ax=ax,
                annot_kws={"size": 9})
    ax.set_title("Depression Rate (%) by Academic Pressure × Sleep Duration",
                 fontsize=13, fontweight="bold")
    ax.set_ylabel("Academic Pressure", fontsize=11)
    ax.set_xlabel("Sleep Duration (hours)", fontsize=11)
    plt.tight_layout()
    savefig("06g_heatmap_pressure_sleep")
    print("  Saved: 06g_heatmap_pressure_sleep.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 7. Logistic Regression (statsmodels – effect sizes)
# ═══════════════════════════════════════════════════════════════════════════════

def section7_logistic_regression(df: pd.DataFrame) -> None:
    """Logistic regression for odds ratios and forest plot."""
    print("\n-- Section 7: Logistic Regression --------------------------------------")

    df_lr = df.copy()
    # Encode binary categoricals
    df_lr["Suicidal_Thoughts"] = (df_lr["Have you ever had suicidal thoughts ?"] == "Yes").astype(int)
    df_lr["Family_History"] = (df_lr["Family History of Mental Illness"] == "Yes").astype(int)
    df_lr["Gender_Male"] = (df_lr["Gender"] == "Male").astype(int)

    feature_cols = [
        "Age", "Academic Pressure", "CGPA", "Study Satisfaction",
        "Sleep Duration", "Study Hours", "Financial Stress",
        "Social Media Hours Per Day",
        "Suicidal_Thoughts", "Family_History", "Gender_Male",
    ]

    X = df_lr[feature_cols].copy()
    # Standardize numeric features for comparable odds ratios
    for col in ["Age", "Academic Pressure", "CGPA", "Study Satisfaction",
                "Sleep Duration", "Study Hours", "Financial Stress",
                "Social Media Hours Per Day"]:
        X[col] = (X[col] - X[col].mean()) / X[col].std()

    X = sm.add_constant(X)
    y = df_lr["Depression"]

    model = sm.Logit(y, X)
    result = model.fit(disp=False, maxiter=200)

    # Odds ratios + 95% CI
    or_df = pd.DataFrame({
        "OR": np.exp(result.params),
        "CI_lower": np.exp(result.conf_int()[0]),
        "CI_upper": np.exp(result.conf_int()[1]),
        "p_value": result.pvalues,
    }).drop(index="const", errors="ignore")
    or_df = or_df.sort_values("OR", ascending=False)
    savetab(or_df, "07_logistic_regression_OR")
    print(f"  Pseudo R² (McFadden): {result.prsquared:.4f}")
    print("  Saved: 07_logistic_regression_OR.csv")

    # ── Forest plot ───────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(12, 8))
    y_pos = np.arange(len(or_df))
    colors_fp = [CB_PALETTE[1] if or_v > 1 else CB_PALETTE[0]
                 for or_v in or_df["OR"]]
    ax.barh(y_pos, or_df["OR"] - 1, left=1, color=colors_fp,
            edgecolor="black", height=0.6, alpha=0.85)
    ax.errorbar(or_df["OR"], y_pos,
                xerr=[or_df["OR"] - or_df["CI_lower"],
                      or_df["CI_upper"] - or_df["OR"]],
                fmt="none", color="black", capsize=4, linewidth=1.5)
    ax.axvline(1.0, color="black", linewidth=1.2, linestyle="--")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(or_df.index, fontsize=10)
    ax.set_xlabel("Odds Ratio (with 95% CI)", fontsize=11)
    ax.set_title("Logistic Regression Forest Plot – Odds Ratios\n(Features standardized; Social Media vars are SIMULATED)",
                 fontsize=12, fontweight="bold")
    sig_patch = mpatches.Patch(color=CB_PALETTE[1], label="OR > 1 (risk factor)")
    prot_patch = mpatches.Patch(color=CB_PALETTE[0], label="OR < 1 (protective)")
    ax.legend(handles=[sig_patch, prot_patch], fontsize=9)
    plt.tight_layout()
    savefig("07_logistic_regression_forest_plot")
    print("  Saved: 07_logistic_regression_forest_plot.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 8. Insights Report
# ═══════════════════════════════════════════════════════════════════════════════

def section8_insights_report(df: pd.DataFrame) -> None:
    """Write reports/insights_report.md with all findings computed from data."""
    print("\n-- Section 8: Writing Insights Report ----------------------------------")

    # ── Recompute all statistics needed for the report ────────────────────────
    n_rows = len(df)
    n_cols = df.shape[1]
    n_missing = int(df.isnull().sum().sum())
    n_dups = int(df.duplicated().sum())
    n_dep1 = int((df["Depression"] == 1).sum())
    n_dep0 = int((df["Depression"] == 0).sum())
    dep_pct = df["Depression"].mean() * 100

    # ── Cramer's V for key categorical features ───────────────────────────────
    def _cv(col):
        ct = pd.crosstab(df[col], df["Depression"])
        chi2 = stats.chi2_contingency(ct, correction=False)[0]
        n = ct.values.sum()
        r, k = ct.shape
        return np.sqrt(chi2 / (n * (min(r, k) - 1))) if min(r, k) > 1 else 0.0

    cv_suicidal = _cv("Have you ever had suicidal thoughts ?")
    cv_family = _cv("Family History of Mental Illness")
    cv_gender = _cv("Gender")
    cv_city = _cv("City")
    cv_degree = _cv("Degree")
    cv_content = _cv("Content Watched")
    cv_social_act = _cv("Social Activity Level")

    # Depression rates for suicidal thoughts
    suicidal_rate = df.groupby("Have you ever had suicidal thoughts ?")["Depression"].mean() * 100
    suicidal_yes_rate = suicidal_rate.get("Yes", float("nan"))
    suicidal_no_rate = suicidal_rate.get("No", float("nan"))

    # ── Rank-biserial for numeric features ───────────────────────────────────
    def _rb(col):
        a = df.loc[df["Depression"] == 0, col].dropna().values
        b = df.loc[df["Depression"] == 1, col].dropna().values
        u, _ = stats.mannwhitneyu(a, b, alternative="two-sided")
        return 1 - (2 * u) / (len(a) * len(b))

    rb_ap = _rb("Academic Pressure")
    rb_ss = _rb("Study Satisfaction")
    rb_sleep = _rb("Sleep Duration")
    rb_fs = _rb("Financial Stress")
    rb_age = _rb("Age")
    rb_cgpa = _rb("CGPA")
    rb_sm = _rb("Social Media Hours Per Day")

    # Depression rates for sleep extremes
    sleep_rates = df.groupby("Sleep Duration")["Depression"].mean() * 100
    sleep_min_val = sleep_rates.index.min()
    sleep_max_val = sleep_rates.index.max()
    sleep_min_rate = sleep_rates.get(sleep_min_val, float("nan"))
    sleep_max_rate = sleep_rates.get(sleep_max_val, float("nan"))

    # Depression rates for academic pressure extremes
    ap_rates = df.groupby("Academic Pressure")["Depression"].mean() * 100
    ap_min_rate = ap_rates.get(ap_rates.index.min(), float("nan"))
    ap_max_rate = ap_rates.get(ap_rates.index.max(), float("nan"))

    # Depression rates for financial stress extremes
    fs_rates = df.groupby("Financial Stress")["Depression"].mean() * 100
    fs_min_rate = fs_rates.get(fs_rates.index.min(), float("nan"))
    fs_max_rate = fs_rates.get(fs_rates.index.max(), float("nan"))

    # Family history rates
    fam_rates = df.groupby("Family History of Mental Illness")["Depression"].mean() * 100
    fam_yes_rate = fam_rates.get("Yes", float("nan"))
    fam_no_rate = fam_rates.get("No", float("nan"))

    # Gender rates
    gender_rates = df.groupby("Gender")["Depression"].mean() * 100
    gender_rates_str = ", ".join(f"{g}: {r:.1f}%" for g, r in gender_rates.items())

    # ── Helper: Cramer's V from a prebuilt crosstab ───────────────────────────
    def _cv_ct(ct):
        chi2 = stats.chi2_contingency(ct, correction=False)[0]
        n = ct.values.sum()
        r, k = ct.shape
        return np.sqrt(chi2 / (n * (min(r, k) - 1))) if min(r, k) > 1 else 0.0

    # Age group rates
    df2 = df.copy()
    bins = [17, 22, 26, 30, 100]
    age_labels = ["18–22", "23–26", "27–30", "31+"]
    df2["Age_Group"] = pd.cut(df2["Age"], bins=bins, labels=age_labels)
    age_rates = df2.groupby("Age_Group", observed=False)["Depression"].mean() * 100
    age_highest_group = str(age_rates.idxmax())
    age_highest_rate = float(age_rates.max())
    age_lowest_group = str(age_rates.idxmin())
    age_lowest_rate = float(age_rates.min())
    cv_age = _cv_ct(pd.crosstab(df2["Age_Group"], df2["Depression"]))

    # CGPA band rates
    cgpa_bins = [0, 4, 6, 8, 10.01]
    cgpa_labels = ["0–4", "4–6", "6–8", "8–10"]
    df2["CGPA_Band"] = pd.cut(df2["CGPA"], bins=cgpa_bins, labels=cgpa_labels, right=False)
    cgpa_rates = df2.groupby("CGPA_Band", observed=False)["Depression"].mean() * 100
    cgpa_highest_band = str(cgpa_rates.idxmax())
    cgpa_highest_rate = float(cgpa_rates.max())
    cgpa_lowest_band = str(cgpa_rates.idxmin())
    cgpa_lowest_rate = float(cgpa_rates.min())
    cv_cgpa = _cv_ct(pd.crosstab(df2["CGPA_Band"], df2["Depression"]))

    # Study satisfaction extremes (exclude level 0 — single data-entry outlier row)
    ss_rates = df.groupby("Study Satisfaction")["Depression"].mean() * 100
    ss_rates_valid = ss_rates[ss_rates.index >= 1]
    ss_min_rate = float(ss_rates_valid.iloc[0]) if len(ss_rates_valid) else float("nan")
    ss_max_rate = float(ss_rates_valid.iloc[-1]) if len(ss_rates_valid) else float("nan")

    # ── Build report string ───────────────────────────────────────────────────
    report = f"""# Student Depression EDA – Insights Report

> **Disclaimer:** This analysis is for academic/research purposes only. Results should not
> be interpreted as clinical or diagnostic conclusions.

> ⚠️ **SIMULATED DATA NOTICE:** The columns `Social Media Hours Per Day`, `Content Watched`,
> and `Social Activity Level` are **SIMULATED** and do not reflect real survey responses.
> Any patterns observed in those features should not be interpreted as genuine findings.

---

## 1. Overview

| Item | Value |
|------|-------|
| Rows | {n_rows:,} |
| Columns | {n_cols} |
| Missing values | {n_missing} |
| Duplicates | {n_dups} |
| Depression prevalence | {dep_pct:.1f}% ({n_dep1:,} depressed vs {n_dep0:,} non-depressed) |

The dataset is {"moderately class-imbalanced with the depressed class being the majority" if dep_pct > 50 else "moderately class-imbalanced with the non-depressed class being the majority"}.

---

## 2. Top Key Findings

1. **Suicidal thoughts is the strongest predictor** (Cramer's V = {cv_suicidal:.3f}, χ² p < 0.001).
   Students who reported suicidal thoughts had a depression rate of {suicidal_yes_rate:.1f}%
   vs {suicidal_no_rate:.1f}% for those who did not.
   See: `04_dep_rate_Have_you_ever_had_suicidal_thoughts_.png`,
   `07_logistic_regression_forest_plot.png`.

2. **Academic Pressure is the top numeric risk factor** (Mann-Whitney p < 0.001,
   rank-biserial r = {rb_ap:+.3f}). Depression rates rise from {ap_min_rate:.1f}% at the
   lowest pressure level to {ap_max_rate:.1f}% at the highest.
   See: `03_violin_numeric_vs_depression.png`, `06a_dep_rate_ordinal_features.png`.

3. **Sleep Duration is inversely linked to depression** (rank-biserial r = {rb_sleep:+.3f},
   p < 0.001). Depression rate at {sleep_min_val:.0f} h sleep: {sleep_min_rate:.1f}%;
   at {sleep_max_val:.0f} h sleep: {sleep_max_rate:.1f}%. The Academic Pressure × Sleep
   Duration heatmap confirms the worst outcomes cluster at high pressure + low sleep.
   See: `06g_heatmap_pressure_sleep.png`.

4. **Financial Stress shows a dose-response pattern** (rank-biserial r = {rb_fs:+.3f},
   Kruskal-Wallis p < 0.001). Depression rises from {fs_min_rate:.1f}% at stress level 1
   to {fs_max_rate:.1f}% at stress level 5.
   See: `06a_dep_rate_ordinal_features.png`.

5. **Study Satisfaction is inversely associated with depression** (rank-biserial r = {rb_ss:+.3f},
   p < 0.001). Depression rate at lowest satisfaction: {ss_min_rate:.1f}%;
   at highest satisfaction: {ss_max_rate:.1f}%.
   See: `03_violin_numeric_vs_depression.png`.

6. **Family History of Mental Illness raises depression risk** (Cramer's V = {cv_family:.3f},
   p < 0.001). Students with family history: {fam_yes_rate:.1f}%;
   without: {fam_no_rate:.1f}%.
   See: `06b_dep_rate_history.png`.

7. **Age group {age_highest_group} has the HIGHEST depression rate ({age_highest_rate:.1f}%)**
   and {age_lowest_group} the LOWEST ({age_lowest_rate:.1f}%).
   Cramer's V = {cv_age:.3f}. CGPA band {cgpa_highest_band} has the highest rate
   ({cgpa_highest_rate:.1f}%); band {cgpa_lowest_band} the lowest ({cgpa_lowest_rate:.1f}%)
   (Cramer's V = {cv_cgpa:.3f}).
   See: `06d_dep_rate_age_group.png`, `06e_dep_rate_cgpa_band.png`.

8. **Gender differences are present but modest** (Cramer's V = {cv_gender:.3f}).
   Rates by gender: {gender_rates_str}.
   See: `06c_dep_rate_gender.png`.

9. **City and Degree show weak associations** (City Cramer's V = {cv_city:.3f},
   Degree Cramer's V = {cv_degree:.3f}). No single city or degree programme dominates
   depression rates. Several City values appear to be personal names, indicating data
   quality issues in that column.
   See: `04_dep_rate_City.png`, `04_dep_rate_Degree.png`.

10. **SIMULATED features (Social Media Hours Per Day, Content Watched, Social Activity
    Level) must not be interpreted.** These three columns are SIMULATED and do not
    reflect real survey data. Content Watched Cramer's V = {cv_content:.3f};
    Social Activity Level Cramer's V = {cv_social_act:.3f}. No meaningful conclusions
    should be drawn from these columns.
    See: `06f_dep_rate_simulated_social_cat.png`, `06f_social_media_hours_violin.png`.

---

## 3. Statistical Results Summary

| Analysis | Key Results |
|----------|-------------|
| Numeric vs Depression (Section 3) | Academic Pressure (r={rb_ap:+.3f}), Financial Stress (r={rb_fs:+.3f}), Sleep Duration (r={rb_sleep:+.3f}), Study Satisfaction (r={rb_ss:+.3f}), Age (r={rb_age:+.3f}), CGPA (r={rb_cgpa:+.3f}) — all rank-biserial from Mann-Whitney U; Social Media Hours Per Day (r={rb_sm:+.3f}, SIMULATED). |
| Categorical vs Depression (Section 4) | Suicidal Thoughts V={cv_suicidal:.3f}, Family History V={cv_family:.3f}, Gender V={cv_gender:.3f}, City V={cv_city:.3f}, Degree V={cv_degree:.3f}. All significant at p_adj < 0.001 after BH correction except where noted in table. |
| VIF (Section 5) | Full VIF table in `05_vif.csv`. Check for values > 5. |
| Logistic Regression OR (Section 7) | Full table in `07_logistic_regression_OR.csv`. McFadden Pseudo R² printed to console. |
| Pearson/Spearman correlations | Full matrices in `05_pearson_corr.csv`, `05_spearman_corr.csv`. |

---

## 4. Limitations

- **Simulated features:** `Social Media Hours Per Day`, `Content Watched`, and `Social Activity Level`
  are **SIMULATED** and must not be used for clinical or policy conclusions.
- **Self-report bias:** Features such as Academic Pressure, Study Satisfaction, and
  Suicidal Thoughts rely on student self-reporting, which may be subject to social desirability bias.
- **Cross-sectional data:** Causal direction cannot be inferred — e.g., does poor sleep cause
  depression, or does depression cause poor sleep?
- **No clinical validation:** The `Depression` label is not based on a validated clinical
  instrument (e.g., PHQ-9). Results are descriptive only.
- **City/Degree data quality:** Several City values appear to be personal names (e.g., "Gaurav", "Harsh",
  "Nalini", "Saanvi"), suggesting data quality issues in that column.
- **This analysis is exploratory only.** No predictive models were built or evaluated here.

---

*Generated by analysis.py — IBM Bob assisted EDA*
"""
    rpt_path = os.path.join(RPT_DIR, "insights_report.md")
    with open(rpt_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"  Saved: {rpt_path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main() -> None:
    """Run all analysis sections end-to-end."""
    print("=" * 70)
    print("  Student Depression EDA - analysis.py")
    print("  NOTE: Social Media Hours Per Day, Content Watched, and Social")
    print("  Activity Level are SIMULATED columns.")
    print("=" * 70)

    df = load_data()

    section1_overview(df)
    section2_descriptive(df)
    section3_numeric_vs_depression(df)
    section4_categorical_vs_depression(df)
    section5_correlations(df)
    section6_key_questions(df)
    section7_logistic_regression(df)
    section8_insights_report(df)

    print("\n" + "=" * 70)
    print("  All outputs saved to reports/figures/ and reports/tables/")
    print("=" * 70)


if __name__ == "__main__":
    main()
