import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'backend')))

from app.schemas import PatientFeatures
from app.ml_service import predict_ckd
import app.ml_service as ml_service

def test_predict_ckd_valid_input():
    # Load models before testing
    ml_service.load_models()

    patient = PatientFeatures(
        age=48, bp=80, sg=1.020, al=1, su=0, rbc="normal", pc="normal", pcc="notpresent", ba="notpresent",
        bgr=121, bu=36, sc=1.2, sod=135, pot=4.5, hemo=15.4, pcv=44, wbcc=7800, rbcc=5.2,
        htn="yes", dm="yes", cad="no", appet="good", pe="no", ane="no"
    )
    result = predict_ckd(patient)
    assert "prediction" in result
    assert "probability" in result
    assert "important_features" in result
    assert len(result["important_features"]) > 0

    from app.recommender_service import generate_recommendations
    recs = generate_recommendations(patient, result["risk_level"])
    assert len(recs) > 0
    assert any("nephrologist" in r.lower() or "sodium" in r.lower() for r in recs)
