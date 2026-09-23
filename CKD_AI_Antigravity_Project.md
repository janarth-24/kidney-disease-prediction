# Explainable AI-Based Chronic Kidney Disease Risk Prediction System

## 1. Project Overview

Build a complete final-year project titled:

**Explainable AI-Based Chronic Kidney Disease Risk Prediction System**

The system should use patient clinical/laboratory parameters to predict CKD risk using multiple Machine Learning models and explain the prediction using Explainable AI (SHAP).

This project is inspired by the reference paper:

> Wu, C.-C.; Islam, M.M.; Poly, T.N.; Weng, Y.-C. *Artificial Intelligence in Kidney Disease: A Comprehensive Study and Directions for Future Research*. Diagnostics, 2024, 14, 397.

The reference paper is a bibliometric study of AI research in kidney disease. It identifies Machine Learning, Deep Learning, Random Forest, Artificial Neural Networks, prediction, classification, and CKD as important research areas. The proposed implementation below converts those research directions into a practical patient-level ML prototype.

**Important:** The application is a research/decision-support prototype and must not claim to provide a medical diagnosis or replace a qualified healthcare professional.

---

# 2. Main Goal

Develop a web-based AI system that:

1. Accepts patient clinical parameters.
2. Cleans and preprocesses the input.
3. Predicts CKD / No CKD.
4. Produces a probability/risk estimate.
5. Compares multiple ML algorithms.
6. Identifies important clinical features.
7. Uses SHAP for explainable predictions.
8. Stores prediction history.
9. Provides a clean dashboard for users.
10. Provides model-performance metrics for the research/admin section.

---

# 3. Recommended Technology Stack

## Frontend

- React.js
- HTML5
- CSS3
- JavaScript
- Bootstrap or Tailwind CSS
- Chart.js/Recharts for charts

## Backend

- Python
- FastAPI
- Uvicorn
- Pydantic

## Machine Learning

- Pandas
- NumPy
- Scikit-learn
- XGBoost
- SHAP
- Joblib
- Matplotlib
- Seaborn

## Database

Prefer:

- PostgreSQL

Alternative:

- MySQL

## Development

- VS Code / Antigravity
- Git
- GitHub
- Python virtual environment

---

# 4. Dataset

## Primary Dataset

Use a patient-level Chronic Kidney Disease dataset such as the commonly used UCI CKD dataset.

Expected structure:

- Approximately 400 patient records
- 24 clinical input attributes
- 1 target/classification column

Target:

- `ckd`
- `notckd`

## Features

| Feature | Description |
|---|---|
| age | Age |
| bp | Blood Pressure |
| sg | Specific Gravity |
| al | Albumin |
| su | Sugar |
| rbc | Red Blood Cells |
| pc | Pus Cell |
| pcc | Pus Cell Clumps |
| ba | Bacteria |
| bgr | Blood Glucose Random |
| bu | Blood Urea |
| sc | Serum Creatinine |
| sod | Sodium |
| pot | Potassium |
| hemo | Hemoglobin |
| pcv | Packed Cell Volume |
| wbcc | White Blood Cell Count |
| rbcc | Red Blood Cell Count |
| htn | Hypertension |
| dm | Diabetes Mellitus |
| cad | Coronary Artery Disease |
| appet | Appetite |
| pe | Pedal Edema |
| ane | Anemia |
| classification | Target |

Do not fabricate dataset records or performance results. If the dataset is not available locally, provide a clear setup instruction for placing the CSV in the expected data directory.

---

# 5. Project Phases

## Phase 1 — Literature Review

Study:

- Artificial Intelligence
- Machine Learning
- Deep Learning
- CKD prediction
- CKD classification
- Random Forest
- Support Vector Machine
- Artificial Neural Network
- Explainable AI

Output:

`docs/literature_review.md`

---

## Phase 2 — Dataset Collection

Create:

```text
data/
└── kidney_disease.csv
```

Requirements:

- Load CSV using Pandas.
- Display dataset shape.
- Display column names.
- Display data types.
- Detect missing values.
- Detect duplicate records.
- Display class distribution.

---

## Phase 3 — Data Preprocessing

Implement a reusable preprocessing pipeline.

Tasks:

1. Remove unnecessary columns.
2. Clean whitespace and invalid symbols.
3. Normalize categorical values.
4. Convert numerical columns correctly.
5. Handle missing values.
6. Encode categorical variables.
7. Scale numerical features where required.
8. Split into training and testing datasets.

Use:

```python
train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)
```

Avoid data leakage. Fit preprocessing only on the training data.

---

# 6. Exploratory Data Analysis

Generate:

- Target/class distribution
- Age distribution
- Blood pressure distribution
- Serum creatinine distribution
- Blood urea distribution
- Hemoglobin distribution
- Albumin distribution
- Correlation heatmap
- Feature distributions
- Missing-value visualization

Save generated figures under:

```text
reports/figures/
```

---

# 7. Feature Selection

Implement and compare feature-selection approaches where appropriate:

### Method 1
Correlation analysis

### Method 2
Random Forest feature importance

### Method 3
Permutation importance

### Method 4
SHAP feature importance

Do not remove features solely because they appear visually weak unless the experiment documents the reason.

---

# 8. Machine Learning Models

Train and compare:

## Model 1 — Logistic Regression

Baseline classification model.

## Model 2 — Decision Tree

Interpretable tree-based model.

## Model 3 — Random Forest

Important ensemble model for this project.

## Model 4 — Support Vector Machine

Use appropriate scaling.

## Model 5 — XGBoost

Advanced gradient-boosting model.

## Model 6 — Artificial Neural Network

Use a simple dense neural network for tabular data.

---

# 9. Model Training Pipeline

Create a reproducible pipeline:

```text
Raw Dataset
    ↓
Data Validation
    ↓
Cleaning
    ↓
Missing Value Handling
    ↓
Categorical Encoding
    ↓
Feature Scaling
    ↓
Train/Test Split
    ↓
Model Training
    ↓
Hyperparameter Tuning
    ↓
Validation
    ↓
Final Evaluation
    ↓
Model Export
```

Export the selected production model using Joblib.

Example:

```text
models/
├── best_model.joblib
├── preprocessor.joblib
└── feature_names.json
```

---

# 10. Evaluation Metrics

Calculate:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix
- Classification Report

For healthcare screening, pay particular attention to:

- Recall/Sensitivity
- False Negatives
- ROC-AUC

Do not hard-code or invent metric values.

Generate a comparison table:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | Actual result | Actual result | Actual result | Actual result | Actual result |
| Decision Tree | Actual result | Actual result | Actual result | Actual result | Actual result |
| Random Forest | Actual result | Actual result | Actual result | Actual result | Actual result |
| SVM | Actual result | Actual result | Actual result | Actual result | Actual result |
| XGBoost | Actual result | Actual result | Actual result | Actual result | Actual result |
| ANN | Actual result | Actual result | Actual result | Actual result | Actual result |

---

# 11. Explainable AI — SHAP

Implement SHAP explanations.

The prediction response should contain:

```json
{
  "prediction": "CKD",
  "probability": 0.78,
  "risk_level": "High",
  "important_features": [
    {
      "feature": "serum_creatinine",
      "impact": 0.42
    }
  ]
}
```

Do not display an explanation as medical certainty.

Use SHAP to answer:

> Which input features contributed most to this model prediction?

Provide:

### Global Explanation

Which features are generally important across the dataset?

### Local Explanation

Which features influenced this individual prediction?

---

# 12. Risk Level

If probability is displayed, make the threshold configurable.

Example configuration:

```text
LOW
MEDIUM
HIGH
```

Do not present arbitrary thresholds as medically validated thresholds.

Store thresholds in configuration:

```text
backend/config.py
```

Clearly label them as model/application thresholds unless clinically validated.

---

# 13. Backend Architecture

Use FastAPI.

Suggested structure:

```text
backend/
├── app/
│   ├── main.py
│   ├── config.py
│   ├── schemas/
│   │   ├── patient.py
│   │   └── prediction.py
│   ├── api/
│   │   ├── health.py
│   │   ├── prediction.py
│   │   ├── models.py
│   │   └── history.py
│   ├── services/
│   │   ├── preprocessing.py
│   │   ├── prediction_service.py
│   │   └── shap_service.py
│   ├── ml/
│   │   ├── model_loader.py
│   │   └── inference.py
│   └── db/
│       ├── database.py
│       └── models.py
└── requirements.txt
```

---

# 14. API Endpoints

Implement:

## Health Check

```http
GET /api/health
```

Response:

```json
{
  "status": "ok"
}
```

## Prediction

```http
POST /api/predict
```

Input:

Patient clinical parameters.

Output:

- Prediction
- Probability
- Risk level
- Important features
- Model name

## Model Information

```http
GET /api/model-info
```

Return:

- Model name
- Version
- Training date
- Feature count
- Evaluation metrics

## Prediction History

```http
GET /api/predictions
```

## Single Prediction

```http
GET /api/predictions/{id}
```

---

# 15. Frontend Pages

## Page 1 — Landing Page

Display:

**AI-Based CKD Risk Prediction**

Subtitle:

**Machine Learning-Based Clinical Risk Assessment**

Buttons:

- Start Prediction
- Model Performance
- About Project

---

# 16. Patient Input Page

Create a clean form for:

### Demographic

- Age

### Clinical/Laboratory

- Blood Pressure
- Specific Gravity
- Albumin
- Sugar
- Blood Glucose
- Blood Urea
- Serum Creatinine
- Sodium
- Potassium
- Hemoglobin
- Packed Cell Volume
- WBC Count
- RBC Count

### Categorical

- Red Blood Cells
- Pus Cell
- Pus Cell Clumps
- Bacteria
- Hypertension
- Diabetes
- Coronary Artery Disease
- Appetite
- Pedal Edema
- Anemia

Button:

**Predict CKD Risk**

---

# 17. Prediction Result Page

Show:

```text
CKD Risk Assessment
-------------------

Prediction: CKD / NOT CKD

Probability: XX%

Risk Level: LOW / MEDIUM / HIGH

Model: Random Forest / Selected Model
```

Then display:

### Explanation

```text
Important Contributing Features

Serum Creatinine
Blood Urea
Hemoglobin
Albumin
Blood Pressure
```

Add a SHAP visualization.

Include:

> This application is a research prototype and is not a substitute for professional medical diagnosis.

---

# 18. Dashboard

Create an admin/research dashboard containing:

- Total predictions
- CKD predictions
- Non-CKD predictions
- Model accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion matrix
- Feature importance
- SHAP summary

Use charts.

---

# 19. Database Schema

## patients

```text
id
age
bp
sg
al
su
rbc
pc
pcc
ba
bgr
bu
sc
sod
pot
hemo
pcv
wbcc
rbcc
htn
dm
cad
appet
pe
ane
created_at
```

## predictions

```text
id
patient_id
model_name
prediction
probability
risk_level
created_at
```

## model_metrics

```text
id
model_name
accuracy
precision
recall
f1_score
roc_auc
created_at
```

---

# 20. Security and Privacy

Implement basic protections:

- Do not expose database credentials.
- Use environment variables.
- Use `.env`.
- Add `.env` to `.gitignore`.
- Validate API inputs.
- Do not log unnecessary patient information.
- Avoid storing personally identifying information unless explicitly required.
- Use generic patient IDs for the research prototype.

Example:

```text
.env
DATABASE_URL=...
```

---

# 21. Testing

Create:

```text
tests/
├── test_preprocessing.py
├── test_prediction.py
├── test_api.py
└── test_validation.py
```

Test:

- Valid patient input
- Missing fields
- Invalid numeric values
- Invalid categorical values
- Model loading
- Prediction endpoint
- SHAP response
- Database insertion
- API errors

---

# 22. Project Folder Structure

Final structure:

```text
ckd-ai-project/
│
├── backend/
│   ├── app/
│   ├── requirements.txt
│   └── .env.example
│
├── frontend/
│   ├── src/
│   ├── public/
│   └── package.json
│
├── data/
│   ├── raw/
│   │   └── kidney_disease.csv
│   └── processed/
│
├── models/
│   ├── best_model.joblib
│   ├── preprocessor.joblib
│   └── feature_names.json
│
├── notebooks/
│   ├── 01_data_analysis.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_model_explainability.ipynb
│
├── reports/
│   ├── figures/
│   ├── model_comparison.csv
│   └── results.md
│
├── tests/
│
├── docs/
│   ├── literature_review.md
│   ├── methodology.md
│   └── api.md
│
├── README.md
├── .gitignore
└── docker-compose.yml
```

---

# 23. Research Methodology

Use this methodology in the project report:

```text
Problem Identification
        ↓
Literature Review
        ↓
Dataset Collection
        ↓
Data Understanding
        ↓
Data Preprocessing
        ↓
Exploratory Data Analysis
        ↓
Feature Selection
        ↓
Model Development
        ↓
Model Evaluation
        ↓
Model Comparison
        ↓
Explainable AI
        ↓
Backend Development
        ↓
Frontend Development
        ↓
Integration
        ↓
Testing
        ↓
Deployment
```

---

# 24. Expected Research Contribution

The project should demonstrate four main contributions:

### 1. Multi-Model Comparison

Compare several ML approaches for CKD classification.

### 2. Clinical Feature Analysis

Identify important clinical/laboratory parameters.

### 3. Explainable AI

Use SHAP to explain model predictions.

### 4. Deployable Prototype

Integrate the model into a web application.

---

# 25. Important Research Rules

1. Never fabricate accuracy or other performance metrics.
2. Never claim the model is clinically validated.
3. Never claim the system replaces doctors.
4. Clearly distinguish dataset prediction from real-world diagnosis.
5. Use a reproducible train/test split.
6. Prevent data leakage.
7. Save preprocessing and model artifacts together.
8. Record model version and experiment parameters.
9. Keep patient data private.
10. Clearly document limitations.

---

# 26. Future Enhancements

Possible future versions:

- CKD progression prediction
- Multi-stage CKD classification
- Time-series patient monitoring
- Integration with electronic health records
- Explainable treatment-support systems
- Remote patient monitoring
- Acute Kidney Injury prediction
- Personalized risk assessment
- Additional external validation datasets
- Federated learning for privacy-preserving healthcare AI

The reference paper discusses future AI applications including early detection and diagnosis, personalized treatment, medication management, remote monitoring, predictive analytics for complications, and efficient resource allocation.

---

# 27. README Requirements

The generated project must include a complete `README.md` containing:

1. Project title
2. Project description
3. Problem statement
4. Objectives
5. Features
6. Technology stack
7. Dataset description
8. Project architecture
9. Installation
10. Backend setup
11. Frontend setup
12. Model training
13. Running the application
14. API documentation
15. Screenshots placeholders
16. Evaluation metrics
17. Explainable AI
18. Limitations
19. Future work
20. Medical disclaimer
21. License

---

# 28. Development Instructions for Antigravity

Build the project incrementally.

### Step 1

Create the complete folder structure.

### Step 2

Implement dataset loading and validation.

### Step 3

Implement preprocessing.

### Step 4

Implement EDA.

### Step 5

Train all ML models.

### Step 6

Evaluate and compare models.

### Step 7

Select the model based on documented experimental results.

### Step 8

Implement SHAP.

### Step 9

Save model and preprocessing artifacts.

### Step 10

Create FastAPI backend.

### Step 11

Create PostgreSQL/MySQL database integration.

### Step 12

Create React frontend.

### Step 13

Connect frontend to backend.

### Step 14

Create dashboard and charts.

### Step 15

Add tests.

### Step 16

Add documentation.

### Step 17

Run the complete application and fix integration errors.

---

# 29. Quality Requirements

The application should be:

- Responsive
- Clean
- Modern
- Accessible
- Easy to use
- Modular
- Maintainable
- Reproducible
- Properly documented

Use clear naming conventions and type-safe API schemas.

Do not put ML training code directly inside API request handlers. Training and inference must be separate.

---

# 30. Final Deliverables

The final project should contain:

- Complete source code
- Dataset setup instructions
- Data preprocessing pipeline
- EDA notebook
- ML training notebook/script
- Model comparison
- Saved model
- SHAP explanation
- FastAPI backend
- React frontend
- Database
- API documentation
- Unit/integration tests
- README
- Project report material
- Architecture diagram
- Results and graphs

---

# 31. Final Project Statement

**Project Title:**

> **Explainable AI-Based Chronic Kidney Disease Risk Prediction System Using Machine Learning**

**Core pipeline:**

> **CKD Dataset → Preprocessing → EDA → Feature Selection → Multiple ML Models → Evaluation → Best Model → SHAP Explainability → FastAPI → React Dashboard → Prediction**

The system should be implemented as a research prototype for CKD risk assessment and should clearly communicate that predictions require professional medical interpretation.
