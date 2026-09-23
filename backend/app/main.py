from fastapi import FastAPI, Depends, HTTPException, File, UploadFile, Form
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy.orm import Session
from . import schemas, database, ml_service
from .database import engine, get_db

app = FastAPI(title="Explainable AI CKD Risk Prediction API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.on_event("startup")
async def startup_event():
    ml_service.load_models()
    try:
        from . import image_service
        image_service.load_image_model()
    except Exception as e:
        print(f"Image service not fully loaded: {e}")

@app.get("/api/health")
def health_check():
    return {"status": "ok"}

@app.post("/api/predict", response_model=schemas.PredictionResponse)
def predict(patient: schemas.PatientFeatures, db: Session = Depends(get_db)):
    result = ml_service.predict_ckd(patient)
    
    # Save to db
    db_record = database.PredictionRecord(
        age=patient.age,
        bp=patient.bp,
        sg=patient.sg,
        al=patient.al,
        su=patient.su,
        sc=patient.sc,
        hemo=patient.hemo,
        model_name=result["model_name"],
        prediction=result["prediction"],
        probability=result["probability"],
        risk_level=result["risk_level"]
    )
    db.add(db_record)
    db.commit()
    db.refresh(db_record)
    
    from . import recommender_service
    recs = recommender_service.generate_recommendations(patient, result["risk_level"])
    result["recommendations"] = recs
    
    return result

@app.post("/api/predict-multimodal", response_model=schemas.PredictionResponse)
async def predict_multimodal_api(
    file: UploadFile = File(...),
    patient_data: str = Form(...),
    db: Session = Depends(get_db)
):
    import json
    patient_dict = json.loads(patient_data)
    patient = schemas.PatientFeatures(**patient_dict)
    
    contents = await file.read()
    
    result = ml_service.predict_multimodal(patient, contents)
    
    from . import recommender_service
    recs = recommender_service.generate_recommendations(patient, result["risk_level"])
    result["recommendations"] = recs
    
    return result

@app.post("/api/forecast", response_model=schemas.ForecastResponse)
def forecast(patient_history: schemas.PatientHistory):
    if not patient_history.history or len(patient_history.history) < 2:
        raise HTTPException(status_code=400, detail="At least 2 historical records are required for forecasting.")
    result = ml_service.forecast_progression(patient_history.history)
    return result

@app.get("/api/predictions")
def get_predictions(db: Session = Depends(get_db)):
    predictions = db.query(database.PredictionRecord).order_by(database.PredictionRecord.created_at.desc()).limit(50).all()
    return predictions

import pandas as pd
import os

@app.get("/api/model-info")
def get_model_info():
    csv_path = os.path.join(os.path.dirname(__file__), "..", "..", "reports", "model_comparison.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        return df.to_dict(orient="records")
    return []

@app.get("/api/predictions/{id}")
def get_prediction(id: int, db: Session = Depends(get_db)):
    prediction = db.query(database.PredictionRecord).filter(database.PredictionRecord.id == id).first()
    if not prediction:
        raise HTTPException(status_code=404, detail="Prediction not found")
    return prediction

from pydantic import BaseModel

class LoginRequest(BaseModel):
    username: str
    password: str

@app.post("/api/login")
def login(req: LoginRequest):
    # Hardcoded credentials for the prototype
    if req.username == "doctor" and req.password == "ckd2026":
        return {"token": "secure-doctor-token", "name": "Dr. Smith"}
    raise HTTPException(status_code=401, detail="Invalid credentials")

from fastapi import File, UploadFile

@app.post("/api/predict-image")
async def predict_image(file: UploadFile = File(...)):
    try:
        contents = await file.read()
        from . import image_service
        result = image_service.predict_ultrasound(contents)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
