import pandas as pd
import numpy as np
import glob
import os
from sklearn.preprocessing import MinMaxScaler
import joblib

def combine_and_clean_data(data_directory):
    """
    Reads all CSV files in the target directory, combines them, 
    and handles missing/non-numeric data.
    """
    print("1. Searching for CSV files...")
    # Find all CSV files in the 'data/' folder
    all_files = glob.glob(os.path.join(data_directory, "*.csv"))
    
    if not all_files:
        raise ValueError(f"No CSV files found in {data_directory}. Please check the path.")
    
    # Read each CSV into a list and add a 'source_file' column just in case
    df_list = []
    for file in all_files:
        temp_df = pd.read_csv(file)
        # Optional: Keep track of which file the data came from
        temp_df['source_category'] = os.path.basename(file).replace('.csv', '')
        df_list.append(temp_df)
    
    print(f"2. Combining {len(all_files)} files...")
    # Combine all DataFrames into one massive Master DataFrame
    master_df = pd.concat(df_list, ignore_index=True)
    
    print("3. Cleaning data...")
    # Extract only the numerical columns (our 34 features)
    features = master_df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Fill any missing nutritional values with the median of that column
    master_df[features] = master_df[features].fillna(master_df[features].median())
    
    print(f"Success! Master dataset has {master_df.shape[0]} rows and {len(features)} numeric features.")
    
    # Save this master file so we don't have to rebuild it every time
    master_df.to_csv(os.path.join(data_directory, "master_nutrition_cleaned.csv"), index=False)
    
    return master_df, features

def scale_and_save(df, features, model_directory):
    """
    Scales the 34 features and saves the scaler for the web app.
    """
    print("4. Scaling features...")
    scaler = MinMaxScaler()
    scaled_values = scaler.fit_transform(df[features])
    
    # Save the scaler
    scaler_path = os.path.join(model_directory, 'scaler.pkl')
    joblib.dump(scaler, scaler_path)
    print(f"Scaler saved to {scaler_path}")
    
    return scaled_values, scaler

# ==========================================
# EXECUTION BLOCK (Run this to test)
# ==========================================
if __name__ == "__main__":
    # Define our folders based on your new directory structure
    DATA_DIR = "data"
    MODEL_DIR = "models"
    
    # Run the pipeline
    master_dataframe, nutri_features = combine_and_clean_data(DATA_DIR)
    scaled_matrix, saved_scaler = scale_and_save(master_dataframe, nutri_features, MODEL_DIR)
    
    print("\n--- Pipeline Complete ---")
    print(f"First 5 features tracked: {nutri_features[:5]}")