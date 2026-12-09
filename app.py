from pathlib import Path
import json, os, sys
import numpy as np
import pandas as pd
import joblib
import database.models
from flask import Flask, render_template, request, redirect, url_for, flash, session, abort
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from src.train import train
from database.database import Base, engine, SessionLocal
from database.models.user import User
from database.models.profile import SavedProfile

app = Flask(__name__)
app.secret_key = os.environ.get('FLASK_SECRET_KEY', 'dev-only-change-this-secret-before-deployment')
app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE='Lax')
DATA_PATH = ROOT / 'data' / 't2d_digital_twin_complete_treatment_dataset.csv'
MODEL_PATH = ROOT / 'models' / 't2d_hba1c_model.joblib'
EVAL_PATH = ROOT / 'models' / 'evaluation.json'
Base.metadata.create_all(bind=engine)
app.jinja_env.filters['from_json'] = json.loads

EXTRA_FIELDS = {
 'fasting_glucose_mg_dl': 'Fasting blood glucose (mg/dL)',
 'heart_rate_bpm': 'Heart rate (bpm)',
 'smoking_status': 'Smoking status',
 'alcohol_consumption': 'Alcohol consumption',
 'family_history_diabetes': 'Family history of diabetes',
 'kidney_disease': 'Kidney disease',
 'hypertension': 'Hypertension',
 'clinical_notes': 'Clinical notes',
}

def ensure_model():
    if not MODEL_PATH.exists() or not EVAL_PATH.exists(): train()
    return joblib.load(MODEL_PATH)

def get_data(): return pd.read_csv(DATA_PATH)
def get_eval():
    ensure_model(); return json.loads(EVAL_PATH.read_text())
def treatments(df=None):
    df = df if df is not None else get_data()
    cols=['treatment_id','treatment_name','medical_intervention','diet_plan','exercise_plan','lifestyle_plan']
    return df[cols].drop_duplicates('treatment_id').sort_values('treatment_id').to_dict('records')
def current_user():
    uid=session.get('user_id')
    if not uid: return None
    db=SessionLocal()
    try: return db.query(User).filter(User.id==uid).first()
    finally: db.close()
def login_required(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        if not session.get('user_id'):
            flash('Please log in to continue.')
            return redirect(url_for('login', next=request.path))
        return fn(*args, **kwargs)
    return wrapped
def admin_required(fn):
    @wraps(fn)
    def wrapped(*args, **kwargs):
        u=current_user()
        if not u or u.role!='admin': abort(403)
        return fn(*args, **kwargs)
    return wrapped
@app.context_processor
def inject_user(): return {'logged_user': current_user()}

@app.route('/login', methods=['GET','POST'])
def login():
    if request.method=='POST':
        email=request.form.get('email','').strip().lower(); password=request.form.get('password','')
        db=SessionLocal()
        try: user=db.query(User).filter(User.email==email).first()
        finally: db.close()
        if user and check_password_hash(user.password_hash,password):
            session.clear(); session['user_id']=user.id
            return redirect(request.args.get('next') or url_for('dashboard'))
        flash('Email or password was not recognized.')
    return render_template('auth.html', mode='login')

@app.route('/register', methods=['GET','POST'])
def register():
    if request.method=='POST':
        name=request.form.get('full_name','').strip(); email=request.form.get('email','').strip().lower(); pw=request.form.get('password','')
        if not name or not email or len(pw)<8:
            flash('Enter your name, a valid email, and a password of at least 8 characters.')
        else:
            db=SessionLocal()
            try:
                if db.query(User).filter(User.email==email).first(): flash('An account with this email already exists.')
                else:
                    u=User(full_name=name,email=email,password_hash=generate_password_hash(pw),role='patient')
                    db.add(u); db.commit(); db.refresh(u); session.clear(); session['user_id']=u.id
                    flash('Account created. You can now save private profiles.')
                    return redirect(url_for('profiles_page'))
            finally: db.close()
    return render_template('auth.html', mode='register')

@app.route('/logout', methods=['POST'])
@login_required
def logout(): session.clear(); return redirect(url_for('login'))

@app.route('/')
@login_required
def dashboard():
    df=get_data(); ev=get_eval()
    summary=df.groupby('treatment_name').agg(count=('patient_id','count'),avg_hba1c=('followup_hba1c_percent','mean'),avg_improvement=('hba1c_improvement_percent','mean')).reset_index().round(2).to_dict('records')
    return render_template('dashboard.html',active='overview',n=len(df),n_treatments=df.treatment_id.nunique(),avg_hba1c=round(df.followup_hba1c_percent.mean(),2),best=ev['best_model'],results=ev['results'],summary=summary)

@app.route('/patients')
@login_required
def patients_page():
    df=get_data(); q=request.args.get('q','').strip()
    if q: df=df[df.patient_id.str.contains(q,case=False,na=False)]
    return render_template('patients.html',active='patients',patients=df.head(100).to_dict('records'),query=q,total=len(df))

@app.route('/profiles')
@login_required
def profiles_page():
    db=SessionLocal(); u=current_user()
    try:
        query=db.query(SavedProfile)
        if u.role!='admin': query=query.filter(SavedProfile.owner_id==u.id)
        profiles=query.order_by(SavedProfile.updated_at.desc()).all()
        return render_template('profiles.html',active='profiles',profiles=profiles,admin=(u.role=='admin'))
    finally: db.close()

@app.route('/profiles/new', methods=['GET','POST'])
@app.route('/profiles/<int:profile_id>/edit', methods=['GET','POST'])
@login_required
def profile_form(profile_id=None):
    db=SessionLocal(); u=current_user(); profile=None
    try:
        if profile_id:
            profile=db.query(SavedProfile).filter(SavedProfile.id==profile_id).first()
            if not profile: abort(404)
            if u.role!='admin' and profile.owner_id!=u.id: abort(403)
        payload=json.loads(profile.payload_json) if profile else {}
        if request.method=='POST':
            form=request.form
            data={
             'age_years':int(form.get('age_years') or 55),'gender':form.get('gender','Female'),
             'diabetes_duration_years':float(form.get('diabetes_duration_years') or 5),'bmi_kg_m2':float(form.get('bmi_kg_m2') or 29),
             'baseline_hba1c_percent':float(form.get('baseline_hba1c_percent') or 8.3),
             'baseline_systolic_bp_mmhg':float(form.get('baseline_systolic_bp_mmhg') or 137),'baseline_diastolic_bp_mmhg':float(form.get('baseline_diastolic_bp_mmhg') or 82),
             'total_cholesterol_mg_dl':float(form.get('total_cholesterol_mg_dl') or 195),'ldl_mg_dl':float(form.get('ldl_mg_dl') or 116),'hdl_mg_dl':float(form.get('hdl_mg_dl') or 45),'triglycerides_mg_dl':float(form.get('triglycerides_mg_dl') or 145),
             'current_medication_or_treatment':form.get('current_medication_or_treatment','Not specified').strip(), 'current_diet':form.get('current_diet','Not specified').strip(),
             'current_exercise':form.get('current_exercise','Not specified').strip(),'current_lifestyle_and_monitoring':form.get('current_lifestyle_and_monitoring','Not specified').strip(),
             'fasting_glucose_mg_dl':float(form.get('fasting_glucose_mg_dl') or 0), 'heart_rate_bpm':int(form.get('heart_rate_bpm') or 0),
             'smoking_status':form.get('smoking_status','Unknown'),'alcohol_consumption':form.get('alcohol_consumption','Unknown'),
             'family_history_diabetes':form.get('family_history_diabetes','Unknown'),'kidney_disease':form.get('kidney_disease','Unknown'),
             'hypertension':form.get('hypertension','Unknown'),'clinical_notes':form.get('clinical_notes','').strip(),
            }
            name=form.get('display_name','').strip() or f"Patient profile {profile.id if profile else ''}".strip()
            if profile:
                profile.display_name=name; profile.payload_json=json.dumps(data)
            else:
                profile=SavedProfile(owner_id=u.id,display_name=name,payload_json=json.dumps(data)); db.add(profile)
            db.commit(); flash('Profile saved successfully.'); return redirect(url_for('profiles_page'))
        return render_template('profile_form.html',active='profiles',profile=profile,payload=payload,extra_fields=EXTRA_FIELDS)
    finally: db.close()

@app.route('/profiles/<int:profile_id>/delete', methods=['POST'])
@login_required
def profile_delete(profile_id):
    db=SessionLocal(); u=current_user()
    try:
        profile=db.query(SavedProfile).filter(SavedProfile.id==profile_id).first()
        if not profile: abort(404)
        if u.role!='admin' and profile.owner_id!=u.id: abort(403)
        db.delete(profile); db.commit(); flash('Profile deleted.'); return redirect(url_for('profiles_page'))
    finally: db.close()

@app.route('/simulate', methods=['GET', 'POST'])
@login_required
def simulate():
    db = SessionLocal()
    u = current_user()
    try:
        query = db.query(SavedProfile)
        if u.role != 'admin':
            query = query.filter(SavedProfile.owner_id == u.id)
        saved_profiles = query.order_by(SavedProfile.updated_at.desc()).all()

        if request.method == 'POST':
            profile_id = request.form.get('profile_id', type=int)
            if not profile_id:
                flash('Please select a saved patient profile first.')
                return redirect(url_for('simulate'))

            profile_query = db.query(SavedProfile).filter(SavedProfile.id == profile_id)
            if u.role != 'admin':
                profile_query = profile_query.filter(SavedProfile.owner_id == u.id)
            profile = profile_query.first()
            if not profile:
                abort(404)

            patient = json.loads(profile.payload_json)
            patient['display_name'] = profile.display_name
            model = ensure_model()
            results = predict_for_patient(patient, model)
            return render_template(
                'results.html', active='simulate',
                patient=patient, results=results,
                profile_name=profile.display_name
            )

        return render_template('simulate.html', active='simulate', profiles=saved_profiles)
    finally:
        db.close()

def predict_for_patient(patient,model):
    df=get_data(); plans=treatments(df)
    excluded={'patient_id','followup_hba1c_percent','hba1c_change_percent','hba1c_improvement_percent','treatment_success_probability_percent','followup_systolic_bp_mmhg'}
    input_columns=[c for c in df.columns if c not in excluded]
    results=[]
    for plan in plans:
        row=dict(patient); row.update({k:plan[k] for k in ['treatment_id','treatment_name','medical_intervention','diet_plan','exercise_plan','lifestyle_plan']})
        x=pd.DataFrame([{c:row.get(c,np.nan) for c in input_columns}]); value=float(np.clip(model.predict(x)[0],4,15)); baseline=float(row.get('baseline_hba1c_percent',8.0)); improvement=max(0,(baseline-value)/baseline*100) if baseline else 0
        results.append({**plan,'predicted_hba1c':round(value,2),'baseline_hba1c':round(baseline,2),'improvement_pct':round(improvement,1)})
    return sorted(results,key=lambda r:r['predicted_hba1c'])

@app.route('/compare')
@login_required
def compare():
    df=get_data(); summary=df.groupby(['treatment_id','treatment_name','medical_intervention','diet_plan','exercise_plan','lifestyle_plan']).agg(patients=('patient_id','count'),avg_baseline=('baseline_hba1c_percent','mean'),avg_followup=('followup_hba1c_percent','mean'),avg_improvement=('hba1c_improvement_percent','mean'),avg_success=('treatment_success_probability_percent','mean')).reset_index().round(2).to_dict('records')
    return render_template('compare.html',active='compare',summary=summary)
@app.route('/models')
@login_required
def models_page(): return render_template('models.html',active='models',evaluation=get_eval())
@app.route('/theme')
def theme(): return redirect(request.referrer or url_for('dashboard'))

if __name__=='__main__':
    ensure_model()
    # Optional initial admin: set ADMIN_EMAIL and ADMIN_PASSWORD environment variables.
    admin_email=os.environ.get('ADMIN_EMAIL','').strip().lower(); admin_pw=os.environ.get('ADMIN_PASSWORD','')
    if admin_email and admin_pw:
        db=SessionLocal()
        try:
            if not db.query(User).filter(User.email==admin_email).first():
                db.add(User(full_name=os.environ.get('ADMIN_NAME','Research Admin'),email=admin_email,password_hash=generate_password_hash(admin_pw),role='admin')); db.commit()
        finally: db.close()
    app.run(debug=os.environ.get('FLASK_DEBUG','0')=='1')
