# Basic mock for RAG (Retrieval-Augmented Generation) Chatbot
# In a real environment, this would use LangChain + OpenAI/Gemini APIs to search through medical PDFs

def get_chatbot_response(user_query: str) -> str:
    query = user_query.lower()
    
    # Mock knowledge base retrieval based on keywords
    if "treatment" in query or "treat" in query:
        return ("Based on Nephrology Guidelines: Treatment for CKD involves controlling underlying causes "
                "(like hypertension and diabetes). ACE inhibitors or ARBs are typically prescribed to control "
                "blood pressure and reduce proteinuria. Always consult your nephrologist.")
    
    if "diet" in query or "food" in query or "eat" in query:
        return ("According to KDIGO guidelines: A kidney-friendly diet is crucial. You should limit sodium "
                "(<2g/day), restrict dietary protein if not on dialysis, and manage potassium and phosphorus intake. "
                "Avoid processed foods.")
    
    if "stage" in query:
        return ("CKD is classified into 5 stages based on eGFR (Estimated Glomerular Filtration Rate). "
                "Stage 1 is normal eGFR (>90) with kidney damage, while Stage 5 is kidney failure (eGFR <15).")
    
    if "symptom" in query or "feel" in query:
        return ("Early CKD often has no symptoms. In later stages, you might experience fatigue, swelling in ankles "
                "(edema), changes in urination frequency, nausea, and shortness of breath.")
                
    if "hemoglobin" in query:
        return ("Hemoglobin levels often drop in CKD patients, leading to Anemia. This happens because damaged kidneys "
                "produce less Erythropoietin (EPO), a hormone needed to make red blood cells.")
                
    if "creatinine" in query:
        return ("Serum Creatinine is a waste product from muscle breakdown. Healthy kidneys filter it out of the blood. "
                "High creatinine levels indicate impaired kidney function and are used to calculate your eGFR.")

    return ("I am a specialized CKD Medical AI. I can answer questions about Chronic Kidney Disease stages, "
            "dietary recommendations, symptoms, and clinical parameters like creatinine and hemoglobin. "
            "How can I help you today?")
