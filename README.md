# Multimodal & Explainable AI-Based Chronic Kidney Disease Risk Prediction System

## Project Description
A comprehensive, full-stack Artificial Intelligence application designed to predict and forecast the risk of Chronic Kidney Disease (CKD). Moving beyond simple tabular data, this system utilizes a **Multimodal Ensemble Fusion** approach—combining 24 patient clinical/laboratory parameters with medical ultrasound scans. The system features Explainable AI (SHAP) for transparent predictions, time-series forecasting (LSTM) for disease progression, and workflow automation tools like OCR report scanning and an AI chatbot.

## Problem Statement
Chronic Kidney Disease is a silent killer, often remaining undetected until advanced stages. Early detection can significantly improve patient outcomes. However, traditional black-box AI models lack transparency, and unimodal models often miss critical nuances that a combination of clinical data and medical imaging can catch.

## Key Features
- **Multimodal AI Ensemble:** Combines tabular Machine Learning models (Random Forest, XGBoost) with Vision AI (PyTorch CNNs) to evaluate both clinical biomarkers and ultrasound images.
- **Disease Progression Forecasting:** Utilizes Long Short-Term Memory (LSTM) networks to predict a patient's future risk trajectory over several months.
- **Explainable AI (SHAP):** Generates transparent explanations showing clinicians exactly which clinical features (e.g., serum creatinine, hemoglobin) drove the AI's prediction.
- **Clinical Workflow Automation:** Features automated Optical Character Recognition (OCR) for scanning lab reports and NLP-driven Voice Auto-Fill.
- **RAG Chatbot Assistant:** An embedded AI chatbot to assist patients and doctors with result interpretation and dietary recommendations.
- **FastAPI Backend:** A highly performant, type-safe REST API.
- **React Frontend:** An interactive, responsive dashboard featuring Vite, Tailwind CSS, and Recharts.

## Technology Stack
- **Machine Learning & AI:** Scikit-learn, XGBoost, PyTorch, SHAP, Pandas, NumPy
- **Backend:** Python, FastAPI, Uvicorn, SQLAlchemy, SQLite/PostgreSQL
- **Frontend:** React, Tailwind CSS, Recharts, Vite

## Dataset
Uses the Chronic Kidney Disease dataset from the UCI Machine Learning Repository containing 24 clinical attributes (age, blood pressure, specific gravity, albumin, etc.), augmented with medical ultrasound imaging for the vision models.

## Project Architecture
1. **Raw Dataset** -> `download_data.py`
2. **Preprocessing & Training** -> `scripts/train_model.py`
3. **Saved Models** (`models/*.joblib`, `models/*.pt`) loaded by FastAPI (`backend/app/ml_service.py`)
4. **React Frontend** (`frontend/`) consumes the REST API (`/api/predict`, `/api/predict-multimodal`).

## Installation & Setup

### 1. Fetch Dataset & Train Model (Requires Python)
```bash
# In the root directory
pip install -r requirements.txt
python download_data.py
python scripts/train_model.py
```
*(This generates the best tabular and vision models in the `models/` folder)*

### 2. Backend Setup
```bash
cd backend
pip install -r requirements.txt
python -m uvicorn app.main:app --reload
```
The API will be available at `http://localhost:8000`

### 3. Frontend Setup (Requires Node.js)
```bash
cd frontend
npm install
npm run dev
```
The React app will be available at `http://localhost:5173`

## Medical Disclaimer
> **IMPORTANT:** This application is a research prototype and decision-support tool. It is NOT clinically validated and MUST NOT be used as a substitute for professional medical diagnosis or replace a qualified healthcare professional.
