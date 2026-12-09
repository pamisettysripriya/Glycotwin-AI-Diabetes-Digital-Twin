# GlycoTwin AI — AI-Based Digital Twin Framework for Type-2 Diabetes

An interactive Flask web application that constructs a patient-specific Digital Twin profile and predicts follow-up HbA1c outcomes across eight distinct treatment scenarios (`T01`–`T08`).

## Tech Stack
- **Backend:** Python, Flask, SQLite (SQLAlchemy ORM)
- **Machine Learning:** Scikit-learn (`ColumnTransformer`, `GradientBoostingRegressor`), Pandas, NumPy, Joblib
- **Frontend:** HTML, CSS, JavaScript

## Dataset & Model Performance
- **Dataset:** 4,800 patient records (240 clinical trial records + 4,560 synthetic augmented records across 8 treatment protocols)
- **Selected Model:** Gradient Boosting Regressor (Test RMSE: `0.3201`, Test R²: `0.9300`, 5-Fold CV R²: `0.9231`)

## Disclaimer
This software is an academic research prototype developed for exploratory decision-support demonstration only and is not intended for clinical diagnosis or medical prescription.
