# AGENTS.md

This file gives IBM Bob guidance when working in this repository.

## Project Overview
Predict student depression (`Depression` = 1 or 0) from academic, lifestyle,
social-media and background features. Full details are in `plan.md`.

## Data
- File: `data/student_depression_dataset_modified.csv` (5,000 rows, 17 columns, no missing values)
- Target: `Depression` (about 58.6% are 1)
- Drop `id` before modeling.
- Numeric: Age, Academic Pressure, CGPA, Study Satisfaction, Sleep Duration, Study Hours, Financial Stress, Social Media Hours Per Day
- Categorical: Gender, City, Degree, Have you ever had suicidal thoughts ?, Family History of Mental Illness, Content Watched, Social Activity Level
- Social Media Hours Per Day, Content Watched and Social Activity Level are SIMULATED.
  State this in every report, notebook and README that uses them.

## Setup
- Python 3.10+
- Install dependencies with `pip install -r requirements.txt`

## Coding Rules
- Follow `plan.md` step by step. Finish and confirm one step before starting the next.
- Use a scikit-learn `Pipeline` with `ColumnTransformer` for all preprocessing, so no data leaks from test to train.
- Use `random_state=42` everywhere.
- Split train and test with a stratified 80/20 split.
- Use 4-space indentation, snake_case names, and docstrings on every function.
- Keep reusable code in `src/` and exploration in `notebooks/`.
- Save plots to `reports/figures/` and trained models to `models/`.

## Evaluation Rules
- Report accuracy, precision, recall, F1 and ROC-AUC.
- Treat recall on the depressed class as the priority metric.
- Compare results with and without `Have you ever had suicidal thoughts ?`, because it may be too close to the target.

## Do Not
- Do not edit the original CSV in `data/`.
- Do not present results as clinical or diagnostic.
- Do not install packages that are not in `requirements.txt` without asking.
