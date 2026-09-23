import pandas as pd
import numpy as np
import os
import json
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, classification_report
import warnings
warnings.filterwarnings('ignore')

def main():
    print("Starting ML Pipeline...")
    data_path = os.path.join('data', 'raw', 'kidney_disease.csv')
    
    if not os.path.exists(data_path):
        print(f"Dataset not found at {data_path}. Please run download_data.py first.")
        return
        
    df = pd.read_csv(data_path)
    print(f"Loaded dataset with shape: {df.shape}")
    
    # Preprocessing
    print("Preprocessing data...")
    # Drop id column if exists
    if 'id' in df.columns:
        df = df.drop('id', axis=1)
        
    # Clean column names
    df.columns = df.columns.str.strip()
    
    # Handle target variable
    target_col = 'classification' if 'classification' in df.columns else (
        'class' if 'class' in df.columns else df.columns[-1]
    )
    
    # Clean target values
    if df[target_col].dtype == 'O':
        df[target_col] = df[target_col].str.strip()
        df[target_col] = df[target_col].replace({'ckd\t': 'ckd', 'notckd': 'notckd'})
        
    # Map target to 1 (ckd) and 0 (not ckd)
    y = df[target_col].apply(lambda x: 1 if x == 'ckd' else 0)
    X = df.drop(target_col, axis=1)
    
    # Clean features
    # Some numeric columns might have been read as object due to string typos (e.g., '\t?')
    for col in X.columns:
        if X[col].dtype == 'O':
            X[col] = X[col].str.strip()
            X[col] = X[col].replace({'\t?': np.nan, '?': np.nan})
            
    # Convert numerical columns
    numeric_cols = ['age', 'bp', 'sg', 'al', 'su', 'bgr', 'bu', 'sc', 'sod', 'pot', 'hemo', 'pcv', 'wbcc', 'rbcc']
    # Not all datasets name them exactly this way, so we intersect
    numeric_cols = [c for c in numeric_cols if c in X.columns]
    
    for col in numeric_cols:
        X[col] = pd.to_numeric(X[col], errors='coerce')
        
    from sklearn.impute import SimpleImputer
    
    # Fill missing values properly
    num_imputer = SimpleImputer(strategy='median')
    if len(numeric_cols) > 0:
        X[numeric_cols] = num_imputer.fit_transform(X[numeric_cols])
        
    # Categorical columns
    cat_cols = [c for c in X.columns if c not in numeric_cols]
    
    cat_imputer = SimpleImputer(strategy='most_frequent')
    if len(cat_cols) > 0:
        X[cat_cols] = cat_imputer.fit_transform(X[cat_cols])
        
    # Ensure no NaNs remain just in case
    X.fillna(0, inplace=True)
        
    # Label Encoding for categorical
    label_encoders = {}
    for col in cat_cols:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        label_encoders[col] = le
        
    # Save feature names
    feature_names = X.columns.tolist()
    with open(os.path.join('models', 'feature_names.json'), 'w') as f:
        json.dump(feature_names, f)
        
    # Train test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    
    # Scaling
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Save scaler
    joblib.dump(scaler, os.path.join('models', 'preprocessor.joblib'))
    
    from sklearn.svm import SVC
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.naive_bayes import GaussianNB

    # Train Models
    models = {
        'Logistic Regression': LogisticRegression(),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42),
        'XGBoost': XGBClassifier(random_state=42, eval_metric='logloss'),
        'SVM': SVC(probability=True, random_state=42),
        'KNN': KNeighborsClassifier(n_neighbors=5),
        'Naive Bayes': GaussianNB()
    }
    
    results = []
    best_model = None
    best_f1 = 0
    
    print("Training and Evaluating Models...")
    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        roc = roc_auc_score(y_test, y_pred)
        
        results.append({
            'Model': name,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1': f1,
            'ROC-AUC': roc
        })
        
        if f1 > best_f1:
            best_f1 = f1
            best_model = model
            best_model_name = name
            
    # Save comparison report
    results_df = pd.DataFrame(results)
    results_df.to_csv(os.path.join('reports', 'model_comparison.csv'), index=False)
    print("\nModel Comparison:")
    print(results_df)
    
    print(f"\nBest Model: {best_model_name}")
    joblib.dump(best_model, os.path.join('models', 'best_model.joblib'))
    
    print("ML Pipeline completed successfully!")

if __name__ == "__main__":
    main()
