import joblib
import pandas as pd
import numpy as np

print("Loading model and scaler...")
model = joblib.load('stroke_model.pkl')
scaler = joblib.load('scaler.pkl')

print("\n=== MODEL INFO ===\n")
print(f"Model type: {type(model).__name__}")
print(f"Expected features: {scaler.n_features_in_}")

# Try to get feature names if available
if hasattr(scaler, 'feature_names_in_'):
    print("\nExpected feature ORDER:")
    for i, name in enumerate(scaler.feature_names_in_):
        print(f"  [{i}] {name}")

# Test with a CLEARLY high-risk patient
test_patient = {
    'gender': 1,  # Male
    'age': 87,
    'hypertension': 1,
    'heart_disease': 1,
    'ever_married': 1,
    'work_type': 3,  # Private
    'residence_type': 1,  # Urban
    'avg_glucose_level': 250,
    'bmi': 35,
    'smoking_status': 2  # Smokes
}

# Create array in the order your scaler expects
if hasattr(scaler, 'feature_names_in_'):
    feature_order = list(scaler.feature_names_in_)
    features = [test_patient[name] for name in feature_order]
else:
    # Default order (guess)
    features = [test_patient['gender'], test_patient['age'], 
                test_patient['hypertension'], test_patient['heart_disease'],
                test_patient['ever_married'], test_patient['work_type'],
                test_patient['residence_type'], test_patient['avg_glucose_level'],
                test_patient['bmi'], test_patient['smoking_status']]

print(f"\nFeature array: {features}")
features_array = np.array([features])
scaled = scaler.transform(features_array)
pred = model.predict(scaled)[0]
prob = model.predict_proba(scaled)[0][1]

print(f"\n=== PREDICTION ===")
print(f"Prediction: {pred} (1=Stroke, 0=No Stroke)")
print(f"Probability: {prob:.2%}")

if pred == 0 and prob < 0.5:
    print("\n❌ MODEL IS BROKEN - Wrong prediction for high-risk patient!")
    print("Possible issues:")
    print("  1. Model was trained on different features")
    print("  2. Feature order is wrong")
    print("  3. Categorical encoding is different")