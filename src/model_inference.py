import numpy as np
import tensorflow as tf
import pandas as pd
import joblib
import os
from sklearn.metrics.pairwise import cosine_similarity

class NutriPredictor:
    def __init__(self, model_path='models/nutri_lstm_v1.h5', scaler_path='models/scaler.pkl', data_path='data/master_nutrition_cleaned.csv'):
        print("Loading AI Model, Scaler, and Food Database...")
        # Load model without compiling to avoid the Keras bug
        self.model = tf.keras.models.load_model(model_path, compile=False)
        self.scaler = joblib.load(scaler_path)
        
        # Load the food database so we can search it later
        self.food_db = pd.read_csv(data_path)
        # Extract just the 36 numerical columns for the math
        self.features = self.food_db.select_dtypes(include=[np.number]).columns.tolist()
        
    def predict_next_meal(self, meal_sequence):
        # Suppress that annoying UserWarning about feature names
        import warnings
        warnings.filterwarnings("ignore", category=UserWarning)
        
        # 1. Convert to numpy array
        raw_data = np.array(meal_sequence)
        
        # 2. Scale the data
        scaled_input = self.scaler.transform(raw_data)
        
        # 3. Reshape into 3D Tensor
        tensor_input = scaled_input.reshape(1, 2, 36)
        
        # 4. Predict the 3rd meal
        scaled_prediction = self.model.predict(tensor_input)
        
        # 5. Inverse transform back to real numbers
        real_world_prediction = self.scaler.inverse_transform(scaled_prediction)
        
        # 6. Find the closest real food match
        best_food_match = self._find_closest_food(real_world_prediction[0])
        
        return {
            "vector": real_world_prediction[0].tolist(),
            # Force standard string to prevent JSON 500 errors
            "recommendation": str(best_food_match) 
        }

    def _find_closest_food(self, target_vector):
        db_vectors = self.food_db[self.features].values
        target_reshaped = target_vector.reshape(1, -1)
        
        # Calculate Cosine Similarity
        similarities = cosine_similarity(target_reshaped, db_vectors)
        best_match_index = np.argmax(similarities)
        
        # BULLETPROOF FOOD NAME EXTRACTION
        try:
            # Find all columns that contain Text/Strings (excluding numbers)
            text_columns = self.food_db.select_dtypes(exclude=[np.number]).columns.tolist()
            
            if len(text_columns) > 0:
                # Grab the very first text column (usually the Food Name)
                food_name = self.food_db.iloc[best_match_index][text_columns[0]]
            else:
                # Fallback: Just grab whatever the very first column in the CSV is
                first_col = self.food_db.columns[0]
                food_name = self.food_db.iloc[best_match_index][first_col]
                
        except Exception as e:
            food_name = f"Error finding name. Row index: {best_match_index}"
            
        return food_name