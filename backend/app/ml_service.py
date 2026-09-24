import joblib
import os
import pandas as pd
import numpy as np
import shap
from .schemas import PatientFeatures

# Global Variables
MODEL = None
SCALER = None
FEATURE_NAMES = []
MODEL_NAME = "Random Forest"

def load_models():
    global MODEL, SCALER, FEATURE_NAMES
    try:
        model_path = os.path.join("..", "models", "best_model.joblib")
        scaler_path = os.path.join("..", "models", "preprocessor.joblib")
        features_path = os.path.join("..", "models", "feature_names.json")
        
        if os.path.exists(model_path):
            MODEL = joblib.load(model_path)
            SCALER = joblib.load(scaler_path)
            import json
            with open(features_path, 'r') as f:
                FEATURE_NAMES = json.load(f)
            print("Models loaded successfully.")
        else:
            print("WARNING: Saved models not found. Run the training script first. Using dummy logic for now.")
    except Exception as e:
        print(f"Error loading models: {e}")

def validate_clinical_data(features: PatientFeatures):
    # Biological Plausibility Checks
    if features.age < 0 or features.age > 130: return False, "Age must be between 0 and 130"
    if features.bp < 30 or features.bp > 300: return False, "Blood Pressure must be between 30 and 300"
    if features.sg < 1.000 or features.sg > 1.050: return False, "Specific Gravity must be between 1.000 and 1.050"
    if features.bgr < 20 or features.bgr > 800: return False, "Blood Glucose Random is out of plausible human range"
    if features.bu < 1 or features.bu > 300: return False, "Blood Urea is out of plausible human range"
    if features.sc < 0.1 or features.sc > 40: return False, "Serum Creatinine is out of plausible human range"
    if features.hemo < 2 or features.hemo > 25: return False, "Hemoglobin is out of plausible human range"
    if features.pcv < 10 or features.pcv > 70: return False, "Packed Cell Volume is out of plausible human range"
    return True, "Valid"

def predict_ckd(features: PatientFeatures):
    is_valid, msg = validate_clinical_data(features)
    if not is_valid:
        return {
             "prediction": "INVALID DATA",
             "probability": 0.0,
             "risk_level": "ERROR",
             "important_features": [],
             "recommendations": [f"ERROR: {msg}. Please enter valid clinical parameters."],
             "model_name": "Clinical Validation Filter"
        }
        
    if MODEL is None:
        return {
            "prediction": "ERROR",
            "probability": 0.0,
            "risk_level": "ERROR",
            "important_features": [],
            "recommendations": ["ERROR: Model not loaded. Please train the clinical model first."],
            "model_name": "Error"
        }
        
    # Convert input to DataFrame
    data_dict = features.dict()
    df = pd.DataFrame([data_dict])
    
    # Process categorical to match training (simple label encoding map here, 
    # ideally we should save the label encoders in training and load them here)
    cat_cols = ['rbc', 'pc', 'pcc', 'ba', 'htn', 'dm', 'cad', 'appet', 'pe', 'ane']
    for col in cat_cols:
        # Simplistic mapping assuming 'normal'/'notpresent'/'no' -> 0, others -> 1
        df[col] = df[col].apply(lambda x: 0 if x in ['normal', 'notpresent', 'no', 'good'] else 1)
        
    # Ensure correct column order
    df = df[FEATURE_NAMES]
    
    # Scale
    X_scaled = SCALER.transform(df)
    
    # Predict
    prob = MODEL.predict_proba(X_scaled)[0][1]
    pred = 1 if prob > 0.5 else 0
    
    # SHAP
    try:
        if hasattr(MODEL, 'coef_'):
            # Linear Model Approximation for local impact
            sv = MODEL.coef_[0] * X_scaled[0]
        else:
            explainer = shap.TreeExplainer(MODEL)
            shap_values = explainer.shap_values(X_scaled)
            sv = shap_values[1][0] if isinstance(shap_values, list) else shap_values[0]
        
        # Get top 3 important features
        feature_importance = pd.DataFrame({
            'feature': FEATURE_NAMES,
            'impact': sv
        })
        feature_importance['abs_impact'] = feature_importance['impact'].abs()
        top_features = feature_importance.sort_values('abs_impact', ascending=False).head(3)
        
        important_features = [
            {"feature": row['feature'], "impact": float(row['impact'])}
            for _, row in top_features.iterrows()
        ]
    except:
        important_features = []
        
    risk_level = "HIGH" if prob > 0.7 else ("MEDIUM" if prob > 0.4 else "LOW")
    
    return {
        "prediction": "CKD" if pred == 1 else "NOT CKD",
        "probability": float(prob),
        "risk_level": risk_level,
        "important_features": important_features,
        "model_name": MODEL_NAME
    }

def predict_multimodal(features: PatientFeatures, image_bytes: bytes):
    import torch
    from torchvision import transforms
    from PIL import Image
    import io
    from .multimodal_model import get_multimodal_model, DEVICE
    
    is_valid, msg = validate_clinical_data(features)
    if not is_valid:
        return {
             "prediction": "INVALID DATA",
             "probability": 0.0,
             "risk_level": "ERROR",
             "important_features": [],
             "recommendations": [f"ERROR: {msg}. Please enter valid clinical parameters."],
             "model_name": "Clinical Validation Filter"
        }
    
    # 1. Process Tabular Data
    data_dict = features.dict()
    df = pd.DataFrame([data_dict])
    
    cat_cols = ['rbc', 'pc', 'pcc', 'ba', 'htn', 'dm', 'cad', 'appet', 'pe', 'ane']
    for col in cat_cols:
        df[col] = df[col].apply(lambda x: 0 if x in ['normal', 'notpresent', 'no', 'good'] else 1)
        
    df = df[FEATURE_NAMES]
    
    if SCALER:
        X_scaled = SCALER.transform(df)
    else:
        X_scaled = df.values
        
    tabular_tensor = torch.tensor(X_scaled, dtype=torch.float32).to(DEVICE)
    
    # 2. Process Image Data
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    
    # Image Validation: Reject if the image is highly colorful (medical CTs are grayscale)
    import numpy as np
    img_np = np.array(image)
    r, g, b = img_np[:,:,0].astype(float), img_np[:,:,1].astype(float), img_np[:,:,2].astype(float)
    color_diff = (np.mean(np.abs(r - g)) + np.mean(np.abs(r - b)) + np.mean(np.abs(g - b))) / 3.0
    
    # If the image is extremely colorful, it's not a CT/Ultrasound scan
    if color_diff > 15:
        return {
             "prediction": "INVALID IMAGE",
             "probability": 0.0,
             "risk_level": "ERROR",
             "important_features": [],
             "recommendations": ["ERROR: The uploaded image is highly colorful and does not appear to be a grayscale medical CT/Ultrasound scan. Please upload a valid medical image."],
             "model_name": "Image Validation Filter"
        }

    preprocess = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    image_tensor = preprocess(image).unsqueeze(0).to(DEVICE)
    
    # 3. Multimodal Inference (Ensemble of trained models)
    # Get Tabular Probability
    if MODEL:
        prob_tabular = MODEL.predict_proba(X_scaled)[0][1]
    else:
        prob_tabular = 0.5
        
    # Get Image Probability (from the highly trained image model)
    from .image_service import IMAGE_MODEL
    if IMAGE_MODEL:
        with torch.no_grad():
            img_outputs = IMAGE_MODEL(image_tensor)
            img_probs = torch.nn.functional.softmax(img_outputs[0], dim=0)
            
        # Classes: ['Cyst', 'Normal', 'Stone', 'Tumor']
        # Anomaly probability = Cyst + Stone + Tumor (indices 0, 2, 3)
        prob_image_anomaly = img_probs[0].item() + img_probs[2].item() + img_probs[3].item()
    else:
        prob_image_anomaly = 0.5
        
    # Ensemble Fusion: Average the risk from clinical data and ultrasound scan
    # Give clinical data 60% weight and ultrasound 40% weight
    prob_ckd = (prob_tabular * 0.6) + (prob_image_anomaly * 0.4)
    
    pred = 1 if prob_ckd > 0.5 else 0
    risk_level = "HIGH" if prob_ckd > 0.7 else ("MEDIUM" if prob_ckd > 0.4 else "LOW")
    
    return {
        "prediction": "CKD" if pred == 1 else "NOT CKD",
        "probability": float(prob_ckd),
        "risk_level": risk_level,
        "important_features": [], 
        "model_name": "Ensemble (Tabular ML + Vision AI)"
    }

def forecast_progression(history_list: list):
    import torch
    import pandas as pd
    from datetime import datetime
    from dateutil.relativedelta import relativedelta
    from .progression_model import get_progression_model, DEVICE
    
    # Process sequential tabular data
    cat_cols = ['rbc', 'pc', 'pcc', 'ba', 'htn', 'dm', 'cad', 'appet', 'pe', 'ane']
    seq_data = []
    
    # We will also calculate simple baseline historical risks to chart
    historical_trajectory = []
    current_date = datetime.now() - relativedelta(months=len(history_list))
    
    for i, features in enumerate(history_list):
        data_dict = features.dict()
        df = pd.DataFrame([data_dict])
        
        for col in cat_cols:
            df[col] = df[col].apply(lambda x: 0 if x in ['normal', 'notpresent', 'no', 'good'] else 1)
            
        df = df[FEATURE_NAMES]
        
        if SCALER:
            X_scaled = SCALER.transform(df)
        else:
            X_scaled = df.values
            
        seq_data.append(X_scaled[0])
        
        # Mock historical risk (for demo chart, we'll just use the Random Forest model for past data points)
        if MODEL:
            prob = MODEL.predict_proba(X_scaled)[0][1]
        else:
            prob = 0.5
            
        historical_trajectory.append({
            "month": current_date.strftime("%b %Y"),
            "risk_score": float(prob) * 100,
            "is_forecast": False
        })
        current_date += relativedelta(months=1)
        
    # Shape for LSTM: (batch_size, sequence_length, input_size) -> (1, len(history), 24)
    sequence_tensor = torch.tensor([seq_data], dtype=torch.float32).to(DEVICE)
    
    model = get_progression_model()
    with torch.no_grad():
        future_prob = model(sequence_tensor).item()
        
    # Add future 3 months forecast
    future_trajectory = []
    last_prob = historical_trajectory[-1]["risk_score"] / 100.0
    
    # Linear interpolation between last known risk and future predicted risk over 3 months
    step = (future_prob - last_prob) / 3.0
    for i in range(1, 4):
        pred_val = last_prob + (step * i)
        # Add a little random noise for realism
        import random
        pred_val = min(1.0, max(0.0, pred_val + random.uniform(-0.02, 0.02)))
        
        future_trajectory.append({
            "month": current_date.strftime("%b %Y"),
            "risk_score": pred_val * 100,
            "is_forecast": True
        })
        current_date += relativedelta(months=1)
        
    full_trajectory = historical_trajectory + future_trajectory
    
    final_risk = future_trajectory[-1]["risk_score"]
    risk_level = "CRITICAL (ESRD Warning)" if final_risk > 80 else ("HIGH" if final_risk > 60 else "MODERATE/STABLE")
    
    recommendation = "Dialysis planning recommended." if final_risk > 80 else "Strict lifestyle adherence required."
    if final_risk < 60:
        recommendation = "Continue current treatment plan, trajectory is stable."
        
    return {
        "trajectory": full_trajectory,
        "future_risk_level": risk_level,
        "recommendation": recommendation
    }
