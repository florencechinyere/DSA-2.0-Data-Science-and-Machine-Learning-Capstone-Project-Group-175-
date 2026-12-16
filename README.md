# Climate Risk and Health Prediction

This project predicts if a death record is climate sensitive, using age, gender, zone, location, date, temperature and rainfall. The data is from eastern Uganda (2007 to 2022).

## What we need to deliver
1. Jupyter notebooks showing the full machine learning steps
2. Visualizations of the main patterns
3. Model results and comparison
4. Summary of findings and recommendations
5. Explanation of what we did and why

## About the problem
- Type: classification (two classes)
- Target: `is_climate_sensitive` (1 = yes, 0 = no)
- Rows in train data: 3,146
- About 65% of records are 1 and 35% are 0
- Metrics: accuracy, precision, recall, F1 score, ROC-AUC
- The train data is split into training and validation sets. The test file is not used.

## Folders
```climate/
├── README.md
├── data/
│   ├── raw/
 original files (not changed)
│   └── processed/   cleaned data and final data for modeling
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_visualization.ipynb
│   ├── 03_eda.ipynb
│   ├── 04_feature_engineering.ipynb
│   ├── 05_modeling.ipynb
│   └── 06_evaluation_optimization.ipynb
├── models/
saved models and model info
└── reports/
final report, scores and charts (figures/)
```

## How to run
Run the notebooks in number order. Each one uses the file made by the one before it.

| Notebook | Uses | Saves |
|---|---|---|
| 01_data_cleaning | data/raw/train.csv | data/processed/climate_clean.csv |
| 02_visualization and 03_eda | climate_clean.csv | charts |
| 04_feature_engineering | climate_clean.csv | data/processed/climate_features.csv |
| 05_modeling | climate_features.csv | reports/model_comparison.csv |
| 06_evaluation_optimization | climate_features.csv | models/ (final_model, model_train80, model_info), reports/final_metrics.csv |

## Main results
- **Final model:**
- tuned Gradient Boosting.
-  On the validation set (630 records the model never saw while learning) it gets accuracy 0.76 and ROC-AUC 0.84.
- **Compared with a simple rule**
- (age 4 or below = climate sensitive, about 74% accuracy), the model finds more of the climate sensitive deaths (about 89% against 74%), but gives more false alarms.
- **What drives it:** age, and a change in how deaths were labelled around 2018 (mostly babies). Same-day weather adds nothing in this data.
- **Where it works:** new records from the same years, and new places in the same area. It does not hold for later years (ROC-AUC falls to about 0.60 when it is trained on 2007 to 2017 and tested on 2018 to 2022).
- **Which model the scores belong to:** the scores above come from the model trained on 80% of the train file. After testing, the same model with the same settings was trained again on all 3,146 records and saved as `models/final_model.joblib`. That refitted model has seen every record, so its own score cannot be measured.

The full write-up is in `reports/final_report.md`.

Files in `models/`:
- `final_model.joblib`: the final model, refitted on all training records
- `model_train80.joblib`: the model trained on 80% of the records, which the scores come from
- `model_info.json`: settings, number of rows, scores and the 35 feature names

Libraries needed: pandas, numpy, matplotlib, seaborn, scikit-learn, scipy, job lib, jupyterlab

## Columns
| Column | Meaning |
|---|---|
| ID | Record ID |
| zone | Rural or Peri_urban |
| gender | Male or Female |
| deathdate | Date of death |
| age | Age at death |
| avg_temperature, max_temperature, min_temperature | Temperature at that place and date |
| precipitation | Rainfall at that place and date |
| latitude, longitude | Coordinates |
| location | Place of death |
| is_climate_sensitive | Target |
| location_name, district | Added during cleaning 
Data Analysis and Visualisation
The project will explore climate-related mortality patterns using statistical analysis and data visualisation.
The analysis will focus on:
Age distribution of recorded deaths.
Gender distribution of mortality records.
Differences between rural and peri-urban locations.
Temperature patterns, including average, maximum and minimum temperatures.
Rainfall and precipitation patterns.
Geographical distribution of recorded deaths.
Relationships between climate variables and the climate-sensitive target variable.
Visualisations will be created using Matplotlib and Seaborn to communicate important patterns and relationships in the dataset.

