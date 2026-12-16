DSA 2.0 – Data Science and Machine Learning Capstone Projects

Group: 175
Repository: Data Science and Machine Learning Capstone Projects
Author/Contributor: Florence Chinyere

1. Project Overview

This repository contains two Data Science and Machine Learning capstone projects completed as part of the DSA 2.0 programme.

The projects demonstrate practical applications of data analysis, data preprocessing, exploratory data analysis, feature engineering, machine learning, model evaluation, and results interpretation.

Projects Included

1. Climate Risk Analysis and Prediction
2. Financial Stress Prediction Using Mobile Money Data

---

PROJECT 1: CLIMATE RISK ANALYSIS AND PREDICTION

2. Project Overview

This project investigates the relationship between climate-related variables and recorded deaths, using demographic and weather-related information to develop a predictive machine learning model.

The project explores whether available demographic and climate features can help distinguish climate-sensitive deaths from non-climate-sensitive deaths.

Objectives

- Examine patterns in the available mortality and climate data.
- Investigate differences across age groups and geographical locations.
- Explore temperature and rainfall patterns.
- Identify relationships between demographic, temporal and weather-related variables.
- Develop and evaluate machine learning models.
- Interpret model performance and identify limitations.

3. Methodology

The project followed a structured machine learning workflow:

1. Data loading and inspection.
2. Data cleaning and preprocessing.
3. Exploratory Data Analysis (EDA).
4. Data visualization.
5. Feature engineering.
6. Model development and comparison.
7. Model evaluation and optimization.
8. Interpretation of results.

4. Model Performance

The Gradient Boosting model produced the following evaluation results:

Evaluation Metric| Result
Accuracy| 75.71%
Precision| 77.17%
Recall| 89.02%
F1-score| 82.67%
ROC-AUC| 84.02%
Average Precision| 90.49%
Training ROC-AUC| 85.34%
Cross-validation ROC-AUC| 81.76%

Key Findings

- The model distinguished climate-sensitive from non-climate-sensitive deaths better than random guessing.
- It identified more cases than a simple age-based rule.
- Age and a change in labelling around 2018 were the strongest predictive signals.
- The available weather data did not establish a clear weather effect on the target.
- The findings do not establish that weather has no effect.

Limitations and Recommendations

The model should not be used to predict years after 2022 without further validation because the labelling pattern may change.

Recommendations include:

1. Use the model only as a screening tool, particularly for children under five and adults aged 65 and above.
2. Investigate the change in labelling around 2018, especially for babies.
3. Improve climate data by incorporating rainfall and temperature measurements for the 7, 14 and 30 days preceding each recorded death, alongside flood and drought indicators.
4. Include additional individual-level information such as cause of death, health conditions and occupation.
5. Select prediction thresholds according to the needs of the health team.
6. Collect more data for underrepresented age groups and districts other than Iganga.

5. Project 1 Folder

"climate_risk/"

The folder contains:

- "data/" – Raw and processed datasets.
- "notebooks/" – Data cleaning, visualization, EDA, feature engineering, modelling and evaluation notebooks.
- "models/" – Saved machine learning model.
- "reports/" – Evaluation metrics, model comparisons and visualization figures.
- "final_report.md" – Written project report.

---

PROJECT 2: FINANCIAL STRESS PREDICTION USING MOBILE MONEY DATA

6. Project Overview

This project uses six months of mobile-money transaction history to predict customers who may experience liquidity stress within the next 30 days.

The project is designed as a supervised binary classification problem.

Prediction Target

- 0: No liquidity stress.
- 1: Potential liquidity stress.

Objectives

- Analyse mobile-money transaction patterns.
- Identify behavioural indicators associated with potential financial hardship.
- Prepare and transform transaction data for machine learning.
- Develop a supervised classification model.
- Evaluate model performance.
- Support early identification of customers who may require financial assistance.

7. Methodology

The project follows a machine learning workflow involving:

1. Data loading and inspection.
2. Exploratory Data Analysis.
3. Data cleaning and preprocessing.
4. Feature engineering.
5. Model development and comparison.
6. Model evaluation and optimization.
7. Prediction and interpretation.
8. Application development.

8. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Jupyter Notebook
- Streamlit

9. Project 2 Folder

"Project_2_Financial_Stress/"

The folder contains:

- "App.py" – Streamlit application.
- "Financial Stress (Capstone Project).ipynb" – Main project notebook.
- "README.md" – Project documentation.
- "requirements.txt" – Python dependencies.
- "financial_stress_model.joblib" – Saved machine learning model.
- "feature_columns.joblib" – Saved feature information.
- "risk_threshold.joblib" – Saved prediction threshold.
- "artifacts/" – Supporting project artifacts directory.

---

10. Repository Structure

DSA-2.0-Data-Science-and-Machine-Learning-Capstone-Project-Group-175/
│
├── README.md
│
├── climate_risk/
│   ├── data/
│   │   ├── raw/
│   │   └── processed/
│   ├── notebooks/
│   ├── models/
│   ├── reports/
│   │   └── figures/
│   └── final_report.md
│
└── Project_2_Financial_Stress/
    ├── artifacts/
    ├── App.py
    ├── Financial Stress (Capstone Project).ipynb
    ├── README.md
    ├── requirements.txt
    ├── financial_stress_model.joblib
    ├── feature_columns.joblib
    └── risk_threshold.joblib

11. Conclusion

These two capstone projects demonstrate the application of data science and machine learning techniques to practical problems.

The climate risk project explores mortality patterns and predictive modelling using demographic and climate-related information.

The financial stress project applies transaction-based machine learning to identify potential liquidity stress among mobile-money customers.

Together, the projects demonstrate practical experience in data preparation, exploratory analysis, visualization, feature engineering, model development, evaluation and interpretation.

---

DSA 2.0 | Data Science and Machine Learning | Group 175

