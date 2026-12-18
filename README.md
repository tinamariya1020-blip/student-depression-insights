# Student Depression Insights

Statistical analysis and interactive dashboard of student depression, built with **IBM Bob**.

## Problem statement
Student depression is hard to understand from raw survey data. This project finds which academic, lifestyle and background factors are linked to depression, and presents the results as statistical tests, charts and an interactive dashboard.

## Data
- File: `student_depression_dataset_cleaned.csv` (5,000 students, 16 columns, no missing values)
- Target: `Depression` (1 = depressed, about 58.6% of students)
- **Simulated columns:** `Social Media Hours Per Day`, `Content Watched` and `Social Activity Level` were generated because the original data had no social media information. Patterns in them are **not real findings**.

## Project files
| File | Purpose |
|---|---|
| `analysis.py` | Statistics, tests and 300 dpi charts; writes `reports/` |
| `dashboard.py` | Streamlit dashboard with 5 tabs and sidebar filters |
| `requirements.txt` | Python libraries |
| `plan.md`, `AGENTS.md` | Project plan and rules given to IBM Bob |
| `reports/` | Figures, statistics tables and the insights report |

## How to run
```
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python analysis.py
streamlit run dashboard.py
```
The dashboard opens at `http://localhost:8501`.

## Methods
- Chi-square test with Cramér's V for categorical factors
- Mann-Whitney U with point-biserial r for numeric factors
- Variance Inflation Factor (VIF) to check multicollinearity
- Logistic regression for adjusted odds ratios

## Main findings
- Strongest links: suicidal thoughts history, academic pressure, financial stress and low study satisfaction.
- Younger students show higher depression rates than older students.
- Gender, family history and sleep duration show weak or negligible links.
- Results are associations, not causes. The depression label is not from a validated clinical tool.

## Disclaimer
Academic use only. This is not a clinical or diagnostic tool.
