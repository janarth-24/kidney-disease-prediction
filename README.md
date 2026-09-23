# Explainable AI-Based Chronic Kidney Disease Risk Prediction System

## Project Description
A full-stack machine learning application that predicts the risk of Chronic Kidney Disease (CKD) based on 24 patient clinical and laboratory parameters. The system uses Explainable AI (SHAP) to provide interpretable predictions, helping clinicians understand which features most strongly influenced the AI's decision.

## Problem Statement
Chronic Kidney Disease is a silent killer often undetected until advanced stages. Early detection using machine learning on standard clinical parameters can significantly improve patient outcomes. However, black-box AI models lack trust in clinical settings.

## Objectives
- Predict CKD risk accurately using ML algorithms.
- Provide transparent, explainable predictions using SHAP.
- Deliver an easy-to-use web interface for clinicians and researchers.

## Features
- **Data Preprocessing Pipeline:** Automatic handling of missing values, scaling, and encoding.
- **Multiple ML Models:** Compares Random Forest, XGBoost, Logistic Regression, etc.
- **Explainable AI:** SHAP summary plots and local feature impact scoring.
- **FastAPI Backend:** Fast, type-safe Python API.
- **React Frontend:** Interactive patient form and historical prediction dashboard.

## Technology Stack
- **Machine Learning:** Scikit-learn, XGBoost, SHAP, Pandas
- **Backend:** Python, FastAPI, SQLAlchemy, SQLite (default) / PostgreSQL
- **Frontend:** React, Tailwind CSS, Recharts, Vite

## Dataset
Uses the Chronic Kidney Disease dataset from the UCI Machine Learning Repository. It contains ~400 instances with 24 attributes (age, blood pressure, specific gravity, albumin, etc.).

## Project Architecture
1. **Raw Dataset** -> `download_data.py`
2. **Preprocessing & Training** -> `scripts/train_model.py`
3. **Saved Models** (`models/*.joblib`) loaded by FastAPI (`backend/app/ml_service.py`)
4. **React Frontend** (`frontend/`) consumes the REST API (`/api/predict`).

## Installation & Setup

### 1. Fetch Dataset & Train Model (Requires Python)
```bash
# In the root directory
pip install -r requirements.txt
python download_data.py
python scripts/train_model.py
```
*(This generates the best model in the `models/` folder)*

### 2. Backend Setup
```bash
cd backend
pip install -r requirements.txt
uvicorn app.main:app --reload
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
