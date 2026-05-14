import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import joblib

def load_and_clean_data(filepath):
    # Load the Kaggle dataset
    df = pd.read_csv(filepath)
    
    # 1. Identify our 34 nutritional features (adjust names based on your CSV)
    # We exclude 'name', 'id', or 'category' for the actual math
    features = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # 2. Handle missing values
    df[features] = df[features].fillna(df[features].median())
    
    return df, features

# Usage
df, nutri_features = load_and_clean_data('data\master_nutrition_cleaned.csv')