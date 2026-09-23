import pandas as pd
import joblib
import shap
import json
import os
import matplotlib.pyplot as plt

def main():
    print("Loading model and data for SHAP explanation...")
    model = joblib.load(os.path.join('models', 'best_model.joblib'))
    scaler = joblib.load(os.path.join('models', 'preprocessor.joblib'))
    
    with open(os.path.join('models', 'feature_names.json'), 'r') as f:
        feature_names = json.load(f)
        
    data_path = os.path.join('data', 'raw', 'kidney_disease.csv')
    df = pd.read_csv(data_path)
    
    # Simple preprocessing matching the training script to get X
    # In a real scenario, we'd use a saved sklearn Pipeline.
    if 'id' in df.columns: df = df.drop('id', axis=1)
    target_col = 'classification' if 'classification' in df.columns else (
        'class' if 'class' in df.columns else df.columns[-1]
    )
    X = df.drop(target_col, axis=1)
    
    numeric_cols = ['age', 'bp', 'sg', 'al', 'su', 'bgr', 'bu', 'sc', 'sod', 'pot', 'hemo', 'pcv', 'wbcc', 'rbcc']
    numeric_cols = [c for c in numeric_cols if c in X.columns]
    
    for col in numeric_cols:
        X[col] = pd.to_numeric(X[col], errors='coerce')
        X[col].fillna(X[col].median(), inplace=True)
        
    cat_cols = [c for c in X.columns if c not in numeric_cols]
    for col in cat_cols:
        X[col].fillna(X[col].mode()[0], inplace=True)
        X[col] = X[col].astype('category').cat.codes
        
    X.fillna(0, inplace=True)
        
    X_scaled = scaler.transform(X)
    X_scaled_df = pd.DataFrame(X_scaled, columns=feature_names)
    
    print("Calculating SHAP values...")
    # Use TreeExplainer if tree-based model, else KernelExplainer
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_scaled_df)
    except:
        explainer = shap.KernelExplainer(model.predict, shap.sample(X_scaled_df, 50))
        shap_values = explainer.shap_values(X_scaled_df, nsamples=100)
        
    # Generate Global Explanation Plot
    plt.figure()
    # SHAP can return a list for multiclass, or single array for binary depending on model
    if isinstance(shap_values, list):
        shap.summary_plot(shap_values[1], X_scaled_df, show=False)
    else:
        shap.summary_plot(shap_values, X_scaled_df, show=False)
        
    plt.savefig(os.path.join('reports', 'figures', 'shap_summary.png'), bbox_inches='tight')
    print("SHAP summary plot saved to reports/figures/shap_summary.png")
    
if __name__ == "__main__":
    main()
