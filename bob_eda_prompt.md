# Prompt to paste into IBM Bob (Agent mode)

Read `AGENTS.md`, `plan.md` and `requirements.txt` first.

Goal: produce a full insights and statistical analysis of
`data/student_depression_dataset_modified.csv`. Target column: `Depression`.
Do NOT train prediction models in this task. This is analysis only.

## Output rules
- Write everything as Python scripts in `src/` (`analysis.py`) and one notebook `notebooks/01_insights.ipynb`.
- Save every figure to `reports/figures/` as PNG at 300 dpi (`dpi=300`, `bbox_inches="tight"`), size at least 10x6 inches, with titles, axis labels, readable fonts and a colorblind-friendly palette.
- Save every statistics table to `reports/tables/` as CSV.
- Finish with `reports/insights_report.md` that summarizes findings in plain language, with the figures embedded.
- State clearly in the report that Social Media Hours Per Day, Content Watched and Social Activity Level are SIMULATED columns.

## Analysis to do (in this order)

### 1. Data overview
- Shape, dtypes, missing values, duplicate rows, memory use.
- Drop `id`.
- Class balance of `Depression` (counts and %), with a bar chart.

### 2. Descriptive statistics
- Numeric: count, mean, median, std, min, max, Q1, Q3, IQR, skewness, kurtosis.
- Categorical: counts, percentages, number of unique values.
- Outlier check with the IQR rule. Report how many outliers per numeric column.
- Plots: histogram with KDE and boxplot for each numeric column (grid layout), bar chart for each categorical column. Group rare categories (<2%) as "Other".

### 3. Normality
- Shapiro-Wilk on a random sample of 500 per numeric column, plus Q-Q plots.
- Use the result to choose parametric or non-parametric tests below.

### 4. Numeric features vs Depression
- Compare the two groups (Depression 0 vs 1) per numeric feature.
- Use Welch's t-test if roughly normal, else Mann-Whitney U.
- Report test statistic, p-value, and effect size (Cohen's d or rank-biserial).
- Apply Bonferroni or Benjamini-Hochberg correction for multiple tests.
- Plots: violin or box plot by Depression for each numeric feature.

### 5. Categorical features vs Depression
- Chi-square test of independence for each categorical column (use Fisher's exact where counts are below 5).
- Report chi-square, p-value, degrees of freedom and Cramer's V.
- Plots: stacked bar charts showing depression rate (%) per category, sorted by rate.
- For Degree and City, show only the top 10 categories by count.

### 6. Correlation and relationships
- Pearson and Spearman correlation heatmaps for numeric features (annotated, 300 dpi).
- Point-biserial correlation of each numeric feature with Depression, ranked in a bar chart.
- Cramer's V heatmap for categorical features.
- Variance Inflation Factor (VIF) table to check multicollinearity.

### 7. Key questions to answer with plots and tests
- Is depression rate different by Sleep Duration (4.0, 5.5, 7.5, 9.0 hours)?
- How do Academic Pressure, Financial Stress and Study Satisfaction relate to depression?
- Does suicidal thoughts history or family history change the depression rate, and by how much?
- Does depression rate differ by Gender, Age group (bin into 18-22, 23-26, 27-30, 31+) and CGPA band?
- Do Social Media Hours, Content Watched and Social Activity Level differ by depression? (Remember: simulated.)
- Which pairs of features show interaction, e.g. Academic Pressure x Sleep Duration? Show with a heatmap of depression rate.

### 8. Logistic regression for effect sizes (statsmodels, not for prediction)
- Fit `Depression ~ all features` with statsmodels Logit.
- Report odds ratios with 95% confidence intervals and p-values in a table.
- Plot odds ratios as a forest plot, sorted by size.

### 9. Report
- Write `reports/insights_report.md` with sections: Overview, Key Findings (top 10 as bullets), Statistical Results, Limitations, Next Steps.
- Each finding must cite the table or figure that supports it.

## Working style
- Do one numbered section at a time, run it, check the outputs exist, then tell me what you found before moving on.
- If a package is missing from `requirements.txt`, tell me before installing it.
