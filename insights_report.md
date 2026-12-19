# Student Depression EDA – Insights Report

> **Disclaimer:** This analysis is for academic/research purposes only. Results should not
> be interpreted as clinical or diagnostic conclusions.

> ⚠️ **SIMULATED DATA NOTICE:** The columns `Social Media Hours Per Day`, `Content Watched`,
> and `Social Activity Level` are **SIMULATED** and do not reflect real survey responses.
> Any patterns observed in those features should not be interpreted as genuine findings.

---

## 1. Overview

| Item | Value |
|------|-------|
| Rows | 4,997 |
| Columns | 16 |
| Missing values | 0 |
| Duplicates | 0 |
| Depression prevalence | 58.6% (2,927 depressed vs 2,070 non-depressed) |

The dataset is moderately class-imbalanced with the depressed class being the majority.

---

## 2. Top Key Findings

1. **Suicidal thoughts is the strongest predictor** (Cramer's V = 0.564, χ² p < 0.001).
   Students who reported suicidal thoughts had a depression rate of 80.2%
   vs 22.9% for those who did not.
   See: `04_dep_rate_Have_you_ever_had_suicidal_thoughts_.png`,
   `07_logistic_regression_forest_plot.png`.

2. **Academic Pressure is the top numeric risk factor** (Mann-Whitney p < 0.001,
   rank-biserial r = +0.556). Depression rates rise from 50.0% at the
   lowest pressure level to 85.8% at the highest.
   See: `03_violin_numeric_vs_depression.png`, `06a_dep_rate_ordinal_features.png`.

3. **Sleep Duration is inversely linked to depression** (rank-biserial r = -0.077,
   p < 0.001). Depression rate at 4 h sleep: 62.6%;
   at 9 h sleep: 52.6%. The Academic Pressure × Sleep
   Duration heatmap confirms the worst outcomes cluster at high pressure + low sleep.
   See: `06g_heatmap_pressure_sleep.png`.

4. **Financial Stress shows a dose-response pattern** (rank-biserial r = +0.409,
   Kruskal-Wallis p < 0.001). Depression rises from 31.5% at stress level 1
   to 81.2% at stress level 5.
   See: `06a_dep_rate_ordinal_features.png`.

5. **Study Satisfaction is inversely associated with depression** (rank-biserial r = -0.221,
   p < 0.001). Depression rate at lowest satisfaction: 72.6%;
   at highest satisfaction: 44.2%.
   See: `03_violin_numeric_vs_depression.png`.

6. **Family History of Mental Illness raises depression risk** (Cramer's V = 0.055,
   p < 0.001). Students with family history: 61.3%;
   without: 55.9%.
   See: `06b_dep_rate_history.png`.

7. **Age group 18–22 has the HIGHEST depression rate (69.6%)**
   and 31+ the LOWEST (41.8%).
   Cramer's V = 0.204. CGPA band 8–10 has the highest rate
   (60.8%); band 6–8 the lowest (56.5%)
   (Cramer's V = 0.042).
   See: `06d_dep_rate_age_group.png`, `06e_dep_rate_cgpa_band.png`.

8. **Gender differences are present but modest** (Cramer's V = 0.007).
   Rates by gender: Female: 59.0%, Male: 58.2%.
   See: `06c_dep_rate_gender.png`.

9. **City and Degree show weak associations** (City Cramer's V = 0.092,
   Degree Cramer's V = 0.149). No single city or degree programme dominates
   depression rates. Several City values appear to be personal names, indicating data
   quality issues in that column.
   See: `04_dep_rate_City.png`, `04_dep_rate_Degree.png`.

10. **SIMULATED features (Social Media Hours Per Day, Content Watched, Social Activity
    Level) must not be interpreted.** These three columns are SIMULATED and do not
    reflect real survey data. Content Watched Cramer's V = 0.159;
    Social Activity Level Cramer's V = 0.259. No meaningful conclusions
    should be drawn from these columns.
    See: `06f_dep_rate_simulated_social_cat.png`, `06f_social_media_hours_violin.png`.

---

## 3. Statistical Results Summary

| Analysis | Key Results |
|----------|-------------|
| Numeric vs Depression (Section 3) | Academic Pressure (r=+0.556), Financial Stress (r=+0.409), Sleep Duration (r=-0.077), Study Satisfaction (r=-0.221), Age (r=-0.243), CGPA (r=+0.027) — all rank-biserial from Mann-Whitney U; Social Media Hours Per Day (r=+0.301, SIMULATED). |
| Categorical vs Depression (Section 4) | Suicidal Thoughts V=0.564, Family History V=0.055, Gender V=0.007, City V=0.092, Degree V=0.149. All significant at p_adj < 0.001 after BH correction except where noted in table. |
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
