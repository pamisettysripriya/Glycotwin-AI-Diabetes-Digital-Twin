# 🧬 GlycoTwin AI
An AI-powered Digital Twin web application that builds a virtual health profile for Type-2 Diabetes patients, simulates eight distinct treatment plans (`T01`-`T08`), and predicts follow-up HbA1c outcomes using Machine Learning.

This project demonstrates how Predictive Machine Learning and interactive web dashboards can be combined into an exploratory clinical decision-support prototype.

---

## 🚀 Features

### 🔐 User Authentication & Saved Profiles
- Secure registration and login system powered by Flask and SQLite.
- Users can create, save, and manage multiple patient Digital Twin profiles.

### 🧬 Digital Twin Profile Builder
- Captures baseline clinical and lifestyle parameters (Age, Gender, Diabetes Duration, BMI, Baseline HbA1c, Blood Pressure, Cholesterol, Triglycerides, Medication, Diet, Exercise, and Lifestyle).
- Pre-populated with realistic baseline defaults for quick testing and simulation.

### 🧪 8-Scenario Treatment Simulation
- Automatically clones a patient's baseline profile across eight structured treatment protocols (`T01`-`T08`).
- Predicts follow-up HbA1c for every plan and ranks scenarios from lowest predicted HbA1c to highest.

### 📊 Interactive Web Dashboard
- Displays summary KPI metric cards (Baseline HbA1c, Lowest Predicted HbA1c, and Estimated Improvement %).
- Visualizes treatment comparisons using a sorted horizontal bar chart (highlighting the best scenario in green) and ranked scenario cards with progress bars.
- Includes a Dark/Light theme toggle for clear readability.

### 🛡️ Leakage-Free ML Pipeline
- Bundles `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, and the trained `GradientBoostingRegressor` into a single `.joblib` pipeline.
- Removes post-treatment target-leaking columns prior to training and applies identical transformations during live web predictions.

---

## 📸 Screenshots
- Login & Registration Page
- Home Overview Dashboard
- Create a Digital Twin Form
- Digital Twin Simulation Lab
- Ranked Treatment Results & Comparison Chart

---

## 🧠 How It Works
1. Create an account and log into the web application.
2. Build and save a patient's Digital Twin profile with baseline health metrics.
3. Open the Digital Twin Lab, select the saved profile, and run treatment predictions.
4. The backend clones the profile across 8 treatment scenarios (`T01`-`T08`) and runs inference using the trained Gradient Boosting model.
5. View ranked follow-up HbA1c predictions, percentage improvements, and comparison charts on the dashboard.

---

## 📊 Dataset & Model Performance
- **Dataset:** 4,800 patient records (240 clinical trial records + 4,560 balanced synthetic records across 8 treatment scenarios, 21 input predictors, and target `followup_hba1c_percent`).
- **Validation Strategy:** 80:20 stratified train-test split (`3,840` train / `960` test) and 5-fold shuffled cross-validation.
- **Model Comparison:**

| Model | Test MAE | Test RMSE | Test R² | 5-Fold CV R² | Status |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Gradient Boosting Regressor** | **0.2580** | **0.3201** | **0.9300** | **0.9231** | **Selected Model** |
| Linear Regression | 0.2591 | 0.3214 | 0.9294 | 0.9235 | Evaluated |
| Random Forest Regressor | 0.2704 | 0.3350 | 0.9233 | 0.9163 | Evaluated |
| Extra Trees Regressor | 0.2895 | 0.3582 | 0.9123 | 0.9038 | Evaluated |

---

## 🛠 Tech Stack

**Frontend**
- HTML5, CSS3, JavaScript

**Backend**
- Python, Flask

**Machine Learning & Data**
- Scikit-learn (`ColumnTransformer`, `GradientBoostingRegressor`)
- Pandas, NumPy, Joblib

**Database**
- SQLite (SQLAlchemy ORM)

**Libraries**
- `flask`
- `flask-sqlalchemy`
- `flask-login`
- `scikit-learn`
- `pandas`
- `numpy`
- `joblib`

---

## 📂 Project Structure

```text
glycotwin-ai-diabetes-digital-twin
│
├── app.py
├── README.md
│
├── database
│   ├── __init__.py
│   ├── database.py
│   ├── digital_twin_service.py
│   ├── init_db.py
│   ├── prediction_service.py
│   ├── test_db.py
│   └── models
│       ├── __init__.py
│       ├── digital_twin.py
│       ├── patient.py
│       ├── prediction.py
│       ├── profile.py
│       └── user.py
│
├── models
│   └── evaluation.json
│
├── src
│   ├── data_loader.py
│   ├── evaluate.py
│   ├── inference.py
│   ├── preprocessing.py
│   └── train.py
│
├── static
│   └── app.css
│
└── templates
    ├── auth.html
    ├── base.html
    ├── compare.html
    ├── dashboard.html
    ├── models.html
    ├── patients.html
    ├── profile_form.html
    ├── profiles.html
    ├── results.html
    └── simulate.html
```

---

## ⚙️ Installation

Clone the repository:
```bash
git clone [https://github.com/yourusername/glycotwin-ai-diabetes-digital-twin.git](https://github.com/yourusername/glycotwin-ai-diabetes-digital-twin.git)
```

Go to the project directory:
```bash
cd glycotwin-ai-diabetes-digital-twin
```

Create a virtual environment:
```bash
python -m venv .venv
```

Activate the virtual environment:

Windows:
```bash
.venv\Scripts\activate
```

Install dependencies:
```bash
pip install -r requirements.txt
```

---

## ▶ Running the Application

Start the Flask web server:
```bash
python app.py
```

Open your browser and visit:
```text
[http://127.0.0.1:5000](http://127.0.0.1:5000)
```

---

## 🎯 Project Objectives
This project demonstrates:
- Building end-to-end Machine Learning applications with Python and Flask
- Designing leakage-free preprocessing pipelines using `ColumnTransformer`
- Evaluating and comparing multiple regression models with 5-fold cross-validation
- Implementing patient-specific "what-if" Digital Twin scenario simulations
- Creating interactive, real-time web visualizations using HTML, CSS, and JavaScript

---

## 🔮 Future Improvements
- Upload patient lab reports (PDF/CSV) for automatic profile extraction
- Add confidence intervals and SHAP explainability for each treatment prediction
- Support multi-biomarker forecasting (fasting glucose, weight, and lipid trends)
- Expand validation using larger multi-center longitudinal clinical datasets

---

## 📜 License
This project is open-source under the MIT License.
