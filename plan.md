# Student Depression Prediction – Project Plan

## 1. Objective
Build a model that predicts whether a student is depressed (`Depression` = 1 or 0)
from academic, lifestyle, social-media and background factors, and identify which
factors matter most.

## 2. Dataset
- **File:** `student_depression_dataset_modified.csv`
- **Size:** 5,000 rows x 17 columns, no missing values
- **Target:** `Depression` (about 58.6% are 1, so the classes are mildly imbalanced)

| Type | Columns |
|---|---|
| Numeric | Age, Academic Pressure, CGPA, Study Satisfaction, Sleep Duration (hours), Study Hours, Financial Stress, Social Media Hours Per Day |
| Categorical | Gender, City, Degree, Have you ever had suicidal thoughts ?, Family History of Mental Illness, Content Watched, Social Activity Level |
| Drop | `id` (identifier, not a feature) |

> **Note:** Social Media Hours Per Day, Content Watched and Social Activity Level are
> **simulated** columns. Results involving them are for practice or demo only and
> must not be reported as real findings.

## 3. Steps

### Step 1 – Setup
- Create a virtual environment and run `pip install -r requirements.txt`.
- Suggested layout:
  ```
  project/
  ├── data/student_depression_dataset_modified.csv
  ├── notebooks/
  ├── src/
  ├── models/
  ├── plan.md
  └── requirements.txt
  ```

### Step 2 – Data checks
- Confirm shape, dtypes, duplicates and missing values.
- Check the target balance and the value counts of categorical columns.
- Look for outliers in Age, CGPA, Study Hours and Social Media Hours.

### Step 3 – Exploratory data analysis
- Depression rate by Gender, Degree, City, Social Activity Level and Content Watched.
- Distributions of the numeric features split by Depression.
- Correlation heatmap for the numeric features.
- Depression rate by Sleep Duration and Social Media Hours.

### Step 4 – Preprocessing
- Drop `id`.
- Encode binary columns (Gender, suicidal thoughts, family history) as 0/1.
- One-hot encode Degree, City and Content Watched. Group rare categories as "Other".
- Ordinal-encode Social Activity Level (Low=0, Moderate=1, High=2).
- Scale numeric features for linear models.
- Stratified 80/20 train/test split with a fixed `random_state`.
- Put all steps in a scikit-learn `Pipeline` to avoid data leakage.

### Step 5 – Modeling
- **Baseline:** Logistic Regression.
- **Tree models:** Random Forest, Gradient Boosting, XGBoost.
- Use 5-fold stratified cross-validation and tune with `GridSearchCV` or `RandomizedSearchCV`.
- Handle imbalance with class weights first, and SMOTE only if needed.

### Step 6 – Evaluation
- Metrics: accuracy, precision, recall, F1, ROC-AUC.
- Confusion matrix and ROC curve on the test set.
- Prioritize **recall** for the depressed class, since missing a case costs more than a false alarm.

### Step 7 – Explainability
- Feature importance from the best tree model.
- SHAP summary plot to show the direction and size of each factor's effect.
- Check the simulated columns separately to see how much they drive predictions.

### Step 8 – Reporting and saving
- Save the best pipeline with `joblib` into `models/`.
- Summarize findings, limitations and next steps in a short report.

## 4. Risks and Limitations
- **"Have you ever had suicidal thoughts ?"** is very predictive and may be too close to the outcome. Compare results with and without it.
- Simulated columns carry no real signal beyond how they were generated.
- Sleep Duration is a category midpoint (4.0, 5.5, 7.5, 9.0), not a measured value.
- This is a screening-support exercise, not a clinical diagnostic tool.

## 5. Deliverables
- Cleaned EDA notebook
- Training script with the saved model
- Evaluation report with plots
- `requirements.txt` and this `plan.md`
