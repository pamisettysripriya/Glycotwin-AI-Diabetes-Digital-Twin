from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor, ExtraTreesRegressor

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data' / 't2d_digital_twin_complete_treatment_dataset.csv'
MODEL_DIR = ROOT / 'models'
MODEL_DIR.mkdir(exist_ok=True)
TARGET = 'followup_hba1c_percent'

def train():
    df = pd.read_csv(DATA)
    excluded = {'patient_id', TARGET, 'hba1c_change_percent', 'hba1c_improvement_percent', 'treatment_success_probability_percent', 'followup_systolic_bp_mmhg'}
    X = df.drop(columns=[c for c in excluded if c in df.columns])
    y = df[TARGET]
    cat = X.select_dtypes(include=['object', 'category']).columns.tolist()
    num = X.select_dtypes(include=[np.number]).columns.tolist()
    prep = ColumnTransformer([
        ('num', Pipeline([('impute', SimpleImputer(strategy='median')), ('scale', StandardScaler())]), num),
        ('cat', Pipeline([('impute', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(handle_unknown='ignore'))]), cat),
    ])
    models = {
        'Linear Regression': LinearRegression(),
        'Random Forest': RandomForestRegressor(n_estimators=160, random_state=42, min_samples_leaf=2),
        'Gradient Boosting': GradientBoostingRegressor(random_state=42, n_estimators=120, max_depth=2),
        'Extra Trees': ExtraTreesRegressor(n_estimators=160, random_state=42, min_samples_leaf=2),
    }
    strat = df['treatment_id'] if 'treatment_id' in df else None
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=42, stratify=strat)
    results, fitted = [], {}
    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    for name, estimator in models.items():
        pipe = Pipeline([('preprocess', prep), ('model', estimator)])
        pipe.fit(Xtr, ytr)
        pred = pipe.predict(Xte)
        cv_scores = cross_validate(pipe, X, y, cv=cv, scoring={'mae':'neg_mean_absolute_error','r2':'r2'})
        results.append({'model': name, 'test_mae': float(mean_absolute_error(yte, pred)),
            'test_rmse': float(np.sqrt(mean_squared_error(yte, pred))), 'test_r2': float(r2_score(yte, pred)),
            'cv5_mae': float(-cv_scores['test_mae'].mean()), 'cv5_r2': float(cv_scores['test_r2'].mean())})
        fitted[name] = pipe
    results.sort(key=lambda r: r['test_rmse'])
    best_name = results[0]['model']
    # Fit chosen pipeline on the complete dataset for interactive proof-of-concept predictions.
    best = Pipeline([('preprocess', prep), ('model', models[best_name])])
    best.fit(X, y)
    joblib.dump(best, MODEL_DIR / 't2d_hba1c_model.joblib')
    (MODEL_DIR / 'evaluation.json').write_text(json.dumps({'best_model':best_name,'target':TARGET,'rows':len(df),'results':results}, indent=2))
    return results

if __name__ == '__main__':
    for row in train(): print(row)
