"""Load the trained model and compare all treatment plans for one patient."""
from pathlib import Path
import joblib, pandas as pd
from data_loader import DataLoader
BASE_DIR=Path(__file__).resolve().parent.parent
MODEL_DIR=BASE_DIR/"models"
class TreatmentOutcomePredictor:
    def __init__(self):
        model_path=MODEL_DIR/"best_hba1c_model.joblib"
        meta_path=MODEL_DIR/"model_metadata.joblib"
        if not model_path.exists() or not meta_path.exists():
            raise FileNotFoundError("Model not trained yet. Run: python src/train.py")
        self.model=joblib.load(model_path); self.metadata=joblib.load(meta_path)
        self.df=DataLoader.load_dataset()
        self.target="followup_hba1c_percent"
        self.exclude=["patient_id",self.target,"hba1c_change_percent","hba1c_improvement_percent","treatment_success_probability_percent"]
        self.feature_columns=[c for c in self.df.columns if c not in self.exclude]
        self.treatments=self.df[["treatment_id","treatment_name","medical_intervention","diet_plan","exercise_plan","lifestyle_plan"]].drop_duplicates().sort_values("treatment_id").to_dict("records")
    def predict(self, patient_data:dict, treatment:dict)->float:
        row={c:patient_data.get(c) for c in self.feature_columns}
        row.update({k:treatment[k] for k in ["treatment_id","treatment_name","medical_intervention","diet_plan","exercise_plan","lifestyle_plan"]})
        X=pd.DataFrame([row],columns=self.feature_columns)
        return float(self.model.predict(X)[0])
    def compare_treatments(self, patient_data:dict):
        baseline=float(patient_data["baseline_hba1c_percent"]); results=[]
        for t in self.treatments:
            pred=self.predict(patient_data,t)
            results.append({**t,"predicted_followup_hba1c_percent":round(pred,2),"predicted_hba1c_reduction":round(baseline-pred,2),"predicted_improvement_percent":round(max(0,(baseline-pred)/baseline*100),1) if baseline>0 else 0})
        return sorted(results,key=lambda x:x["predicted_followup_hba1c_percent"])
