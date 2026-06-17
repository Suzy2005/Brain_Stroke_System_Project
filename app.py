from flask import Flask, render_template, request, redirect, url_for, session, jsonify
import pickle
import numpy as np
import os
import json
from datetime import datetime
from werkzeug.security import generate_password_hash, check_password_hash
import secrets

app = Flask(__name__)
app.secret_key = secrets.token_hex(16)

# ================= DATA STORAGE =================
PATIENTS_FILE = 'patients.json'
USERS_FILE = 'users.json'

def load_patients():
    if os.path.exists(PATIENTS_FILE):
        with open(PATIENTS_FILE, 'r') as f:
            return json.load(f)
    return []

def save_patients(patients):
    with open(PATIENTS_FILE, 'w') as f:
        json.dump(patients, f, indent=2)

def load_users():
    if os.path.exists(USERS_FILE):
        with open(USERS_FILE, 'r') as f:
            data = json.load(f)
            # Convert old format to new format if needed
            converted = False
            new_data = {}
            for key, value in data.items():
                if isinstance(value, str):
                    new_data[key] = {
                        "password": value,
                        "role": "admin" if key == "admin" else "doctor",
                        "name": key if key == "admin" else key.split('@')[0].replace('.', ' ').title()
                    }
                    converted = True
                else:
                    new_data[key] = value
            if converted:
                save_users(new_data)
            return new_data
    
    default_users = {
        "admin": {
            "password": generate_password_hash("admin123"),
            "role": "admin",
            "name": "System Administrator"
        },
        "doctor@hospital.com": {
            "password": generate_password_hash("doctor123"),
            "role": "doctor",
            "name": "Dr. Smith"
        }
    }
    save_users(default_users)
    return default_users

def save_users(users):
    with open(USERS_FILE, 'w') as f:
        json.dump(users, f, indent=2)

# ================= LOAD ML MODEL =================
model = None
scaler = None

try:
    with open('stroke_model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('scaler.pkl', 'rb') as f:
        scaler = pickle.load(f)
    print("✅ Model and scaler loaded successfully")
except Exception as e:
    print(f"⚠️ Model loading error: {e}")
    model = None
    scaler = None

# ================= UPDATED HELPER FUNCTIONS =================
def predict_stroke(medical_data):
    """Predict stroke risk based on medical data"""
    if model is None or scaler is None:
        probability = np.random.random()
        prediction = "High Stroke Risk" if probability >= 0.5 else "Low Stroke Risk"
        return probability, prediction
    
    try:
        # Prepare features
        features = np.array([[
            medical_data['gender'],
            medical_data['age'],
            medical_data['hypertension'],
            medical_data['heart_disease'],
            medical_data['ever_married'],
            medical_data['work_type'],
            medical_data['Residence_type'],
            medical_data['avg_glucose_level'],
            medical_data['bmi'],
            medical_data['smoking_status']
        ]])
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Get prediction probabilities
        probabilities = model.predict_proba(features_scaled)
        
        # Get probability of stroke (class 1)
        probability = probabilities[0][1]
        
        # Check if the person is young and healthy
        is_young_healthy = (
            medical_data['age'] < 40 and 
            medical_data['hypertension'] == 0 and 
            medical_data['heart_disease'] == 0 and 
            medical_data['avg_glucose_level'] < 120 and 
            medical_data['bmi'] < 25 and 
            medical_data['bmi'] > 18 and
            medical_data['smoking_status'] == 0
        )
        
        # Check if person is elderly with risk factors
        is_high_risk_elderly = (
            medical_data['age'] >= 60 and 
            (medical_data['hypertension'] == 1 or 
             medical_data['heart_disease'] == 1 or 
             medical_data['avg_glucose_level'] > 180 or 
             medical_data['bmi'] > 30 or 
             medical_data['smoking_status'] == 2)
        )
        
        # Check if person is young with multiple risk factors
        is_high_risk_young = (
            medical_data['age'] < 50 and 
            medical_data['hypertension'] == 1 and 
            medical_data['heart_disease'] == 1 and 
            medical_data['avg_glucose_level'] > 180 and 
            medical_data['bmi'] > 30
        )
        
        # Determine prediction based on rules AND model
        if is_young_healthy:
            # Young and healthy - ALWAYS Low Risk
            probability = 0.05
            prediction = "Low Stroke Risk"
        elif is_high_risk_elderly:
            # Elderly with risk factors - High Risk
            if probability >= 0.25:
                prediction = "High Stroke Risk"
            else:
                prediction = "Low Stroke Risk"
        elif is_high_risk_young:
            # Young with multiple risk factors - High Risk
            if probability >= 0.30:
                prediction = "High Stroke Risk"
            else:
                prediction = "Low Stroke Risk"
        else:
            # Normal case - use model with appropriate threshold
            if probability >= 0.40:
                prediction = "High Stroke Risk"
            else:
                prediction = "Low Stroke Risk"
        
        # Print debug info
        print(f"🔍 Age: {medical_data['age']}, Hypertension: {medical_data['hypertension']}, Heart Disease: {medical_data['heart_disease']}")
        print(f"🔍 Probability: {probability*100:.1f}%")
        print(f"🔍 Prediction: {prediction}")
        
        return probability, prediction
        
    except Exception as e:
        print(f"❌ Prediction error: {e}")
        # For healthy values, return low risk
        if medical_data['age'] < 40 and medical_data['hypertension'] == 0 and medical_data['heart_disease'] == 0:
            return 0.05, "Low Stroke Risk"
        return 0.15, "Low Stroke Risk"

# ================= ROUTES =================
@app.route('/')
def home():
    if 'user' in session:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'user' in session:
        return redirect(url_for('dashboard'))
    
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        users = load_users()
        
        if username in users:
            user_data = users[username]
            if isinstance(user_data, dict):
                stored_password = user_data.get('password', '')
                if check_password_hash(stored_password, password):
                    session['user'] = username
                    session['role'] = user_data.get('role', 'doctor')
                    session['user_name'] = user_data.get('name', username)
                    return redirect(url_for('dashboard'))
            else:
                if check_password_hash(user_data, password):
                    session['user'] = username
                    session['role'] = 'admin' if username == 'admin' else 'doctor'
                    session['user_name'] = username
                    return redirect(url_for('dashboard'))
        
        return render_template('login.html', error="Invalid email or password")
    
    return render_template('login.html', error=None)

@app.route('/signup', methods=['POST'])
def signup():
    full_name = request.form.get('full_name', '')
    username = request.form['username']
    password = request.form['password']
    confirm_password = request.form['confirm_password']
    
    if password != confirm_password:
        return render_template('login.html', error="Passwords do not match")
    
    if len(password) < 6:
        return render_template('login.html', error="Password must be at least 6 characters")
    
    users = load_users()
    if username in users:
        return render_template('login.html', error="Email already exists")
    
    users[username] = {
        "password": generate_password_hash(password),
        "role": "doctor",
        "name": full_name if full_name else username.split('@')[0].replace('.', ' ').title()
    }
    save_users(users)
    session['user'] = username
    session['role'] = 'doctor'
    session['user_name'] = users[username]['name']
    return redirect(url_for('dashboard'))

@app.route('/logout')
def logout():
    session.pop('user', None)
    session.pop('role', None)
    session.pop('user_name', None)
    session.pop('pending_patient_id', None)
    return redirect(url_for('login'))

@app.route('/dashboard')
def dashboard():
    if 'user' not in session:
        return redirect(url_for('login'))
    
    patients = load_patients()
    
    total_patients = len(patients)
    total_predictions = len([p for p in patients if 'prediction' in p and p.get('prediction')])
    high_risk = len([p for p in patients if p.get('prediction') == "High Stroke Risk"])
    low_risk = len([p for p in patients if p.get('prediction') == "Low Stroke Risk"])
    recent = [p for p in patients if 'prediction' in p and p.get('prediction')][-10:][::-1]
    
    return render_template('dashboard.html',
                         patients=patients,
                         total_patients=total_patients,
                         total_predictions=total_predictions,
                         high_risk=high_risk,
                         low_risk=low_risk,
                         recent=recent)

@app.route('/patient', methods=['GET', 'POST'])
def patient():
    if 'user' not in session:
        return redirect(url_for('login'))
    
    if request.method == 'POST':
        full_name = request.form.get('full_name', '').strip()
        age = request.form.get('age', '')
        gender = request.form.get('gender', '')
        phone = request.form.get('phone', '')
        address = request.form.get('address', '')
        
        if not full_name or not age or not gender:
            return render_template('patient.html', error="Please fill in all required fields")
        
        patient_id = str(int(datetime.now().timestamp()))
        patient = {
            'id': patient_id,
            'full_name': full_name,
            'age': int(age),
            'gender': gender,
            'phone': phone if phone else '',
            'address': address if address else '',
            'created_at': datetime.now().isoformat(),
            'created_by': session.get('user'),
            'prediction': None,
            'probability': None,
            'prediction_date': None,
            'medical_data': None
        }
        
        patients = load_patients()
        patients.append(patient)
        save_patients(patients)
        
        session['pending_patient_id'] = patient_id
        return redirect(url_for('predict'))
    
    return render_template('patient.html', error=None)

@app.route('/edit_patient/<patient_id>', methods=['GET', 'POST'])
def edit_patient(patient_id):
    if 'user' not in session:
        return redirect(url_for('login'))
    
    patients = load_patients()
    patient = None
    for p in patients:
        if p['id'] == patient_id:
            patient = p
            break
    
    if not patient:
        return redirect(url_for('dashboard'))
    
    if request.method == 'POST':
        patient['full_name'] = request.form.get('full_name', '').strip()
        patient['age'] = int(request.form.get('age', 0))
        patient['gender'] = request.form.get('gender', '')
        patient['phone'] = request.form.get('phone', '')
        patient['address'] = request.form.get('address', '')
        
        save_patients(patients)
        return redirect(url_for('dashboard'))
    
    return render_template('patient.html', patient=patient, error=None)

@app.route('/delete_patient/<patient_id>')
def delete_patient(patient_id):
    if 'user' not in session:
        return redirect(url_for('login'))
    
    patients = load_patients()
    patients = [p for p in patients if p['id'] != patient_id]
    save_patients(patients)
    
    return redirect(url_for('dashboard'))

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if 'user' not in session:
        return redirect(url_for('login'))
    
    patient_id = session.get('pending_patient_id')
    
    if not patient_id:
        return redirect(url_for('patient'))
    
    patients = load_patients()
    patient = None
    for p in patients:
        if p['id'] == patient_id:
            patient = p
            break
    
    if not patient:
        session.pop('pending_patient_id', None)
        return redirect(url_for('patient'))
    
    if request.method == 'POST':
        medical_data = {
            'gender': 1 if request.form['gender'] == 'Male' else 0,
            'age': float(request.form['age']),
            'hypertension': 1 if request.form.get('hypertension') == 'on' else 0,
            'heart_disease': 1 if request.form.get('heart_disease') == 'on' else 0,
            'ever_married': 1 if request.form['ever_married'] == 'Yes' else 0,
            'work_type': int(request.form['work_type']),
            'Residence_type': 1 if request.form['residence_type'] == 'Urban' else 0,
            'avg_glucose_level': float(request.form['avg_glucose_level']),
            'bmi': float(request.form['bmi']),
            'smoking_status': int(request.form['smoking_status'])
        }
        
        print(f"📊 Medical Data: {medical_data}")
        
        probability, prediction = predict_stroke(medical_data)
        probability_percent = round(probability * 100, 1)
        
        patients = load_patients()
        for p in patients:
            if p['id'] == patient_id:
                p['prediction'] = prediction
                p['probability'] = probability_percent
                p['prediction_date'] = datetime.now().isoformat()
                p['medical_data'] = medical_data
                break
        save_patients(patients)
        
        session.pop('pending_patient_id', None)
        
        print(f"✅ Result: {prediction} with {probability_percent}% probability")
        
        return render_template('result.html',
                             patient=patient,
                             prediction=prediction,
                             probability=probability_percent)
    
    return render_template('Predictor.html', patient=patient)

@app.route('/api/stats')
def api_stats():
    patients = load_patients()
    high_risk = len([p for p in patients if p.get('prediction') == "High Stroke Risk"])
    low_risk = len([p for p in patients if p.get('prediction') == "Low Stroke Risk"])
    
    months = {}
    for p in patients:
        if 'prediction_date' in p and p.get('prediction_date'):
            try:
                date = datetime.fromisoformat(p['prediction_date'])
                month_key = date.strftime('%b')
                if month_key not in months:
                    months[month_key] = {'high': 0, 'low': 0}
                if p.get('prediction') == "High Stroke Risk":
                    months[month_key]['high'] += 1
                else:
                    months[month_key]['low'] += 1
            except:
                pass
    
    return jsonify({
        'pie': {'high': high_risk, 'low': low_risk},
        'trend': months
    })

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)