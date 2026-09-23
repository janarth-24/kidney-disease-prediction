from .schemas import PatientFeatures

def generate_recommendations(features: PatientFeatures, risk_level: str):
    recommendations = []
    
    if risk_level in ["HIGH", "MEDIUM"]:
        recommendations.append("Schedule a follow-up consultation with a nephrologist immediately.")
    
    # Blood Pressure (bp)
    if features.bp > 130:
        recommendations.append("High Blood Pressure detected: Reduce sodium intake to less than 2,000 mg per day. Avoid processed foods.")
    
    # Potassium (pot)
    if features.pot > 5.0:
        recommendations.append("High Potassium detected: Limit high-potassium foods like bananas, oranges, potatoes, and tomatoes.")
    elif features.pot < 3.5:
        recommendations.append("Low Potassium detected: Consider dietary sources of potassium or supplements if approved by a physician.")
        
    # Serum Creatinine (sc)
    if features.sc > 1.2:
        recommendations.append("Elevated Serum Creatinine: Avoid excessive protein intake. A low-protein diet may be beneficial to reduce kidney workload.")
        
    # Sugar (su) or Diabetes (dm)
    if features.su > 0 or features.dm == "yes":
        recommendations.append("Blood sugar indication: Maintain strict glycemic control. Avoid sugary drinks and simple carbohydrates.")
        
    # Hemoglobin (hemo) or Anemia (ane)
    if features.hemo < 12.0 or features.ane == "yes":
        recommendations.append("Anemia indication: Ensure adequate iron, vitamin B12, and folate intake. Anemia is a common complication of CKD.")
        
    # General CKD lifestyle
    if risk_level == "HIGH":
        recommendations.append("Ensure adequate hydration, but do not overhydrate if fluid retention is an issue. Avoid NSAIDs (like ibuprofen) which can harm kidneys.")
        
    if not recommendations:
        recommendations.append("Continue maintaining a healthy, balanced diet. Monitor blood pressure and schedule routine checkups.")
        
    return recommendations
