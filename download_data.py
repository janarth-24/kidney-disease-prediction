import pandas as pd
import numpy as np
import urllib.request
from scipy.io import arff
import os
import io

def download_and_save_data():
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00336/Chronic_Kidney_Disease.rar"
    print("Please download the dataset from the UCI Machine Learning Repository manually if automated fetch fails:")
    print("URL: https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease")
    
    # Since it's a RAR file in UCI, it's annoying to extract without unrar. 
    # Let's try downloading from a reliable CSV mirror (like a known github repo) or fetching via ucimlrepo
    try:
        print("Installing ucimlrepo to fetch data automatically...")
        os.system("pip install ucimlrepo")
        
        from ucimlrepo import fetch_ucirepo 
  
        # fetch dataset 
        chronic_kidney_disease = fetch_ucirepo(id=336) 
          
        # data (as pandas dataframes) 
        X = chronic_kidney_disease.data.features 
        y = chronic_kidney_disease.data.targets 
        
        # Combine into one dataframe
        df = pd.concat([X, y], axis=1)
        
        # Save to CSV
        output_path = os.path.join("data", "raw", "kidney_disease.csv")
        df.to_csv(output_path, index=False)
        print(f"Dataset successfully downloaded and saved to {output_path}")
        print(f"Shape: {df.shape}")
        
    except Exception as e:
        print(f"Error fetching data: {e}")

if __name__ == "__main__":
    download_and_save_data()
