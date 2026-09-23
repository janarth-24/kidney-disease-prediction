from pydantic import BaseModel
from typing import Optional, List, Dict

class PatientFeatures(BaseModel):
    age: Optional[float] = 50.0
    bp: Optional[float] = 80.0
    sg: Optional[float] = 1.020
    al: Optional[float] = 0.0
    su: Optional[float] = 0.0
    rbc: Optional[str] = "normal"
    pc: Optional[str] = "normal"
    pcc: Optional[str] = "notpresent"
    ba: Optional[str] = "notpresent"
    bgr: Optional[float] = 120.0
    bu: Optional[float] = 40.0
    sc: Optional[float] = 1.2
    sod: Optional[float] = 135.0
    pot: Optional[float] = 4.5
    hemo: Optional[float] = 15.0
    pcv: Optional[float] = 44.0
    wbcc: Optional[float] = 8000.0
    rbcc: Optional[float] = 5.2
    htn: Optional[str] = "no"
    dm: Optional[str] = "no"
    cad: Optional[str] = "no"
    appet: Optional[str] = "good"
    pe: Optional[str] = "no"
    ane: Optional[str] = "no"

class ImportantFeature(BaseModel):
    feature: str
    impact: float

class PredictionResponse(BaseModel):
    prediction: str
    probability: float
    risk_level: str
    important_features: List[ImportantFeature]
    model_name: str
    recommendations: Optional[List[str]] = []

class PatientHistory(BaseModel):
    history: List[PatientFeatures]

class ForecastDataPoint(BaseModel):
    month: str
    risk_score: float
    is_forecast: bool

class ForecastResponse(BaseModel):
    trajectory: List[ForecastDataPoint]
    future_risk_level: str
    recommendation: str
