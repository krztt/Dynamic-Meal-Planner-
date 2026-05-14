from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
from src.model_inference import NutriPredictor
import numpy as np

app = Flask(__name__)
# CORS allows your frontend HTML/React to talk to this backend safely
CORS(app) 

# Initialize our AI predictor
predictor = NutriPredictor()

@app.route('/')
def home():
    # This looks inside the 'templates' folder for index.html
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def get_recommendation():
    try:
        # Get the JSON data sent by the user's browser
        data = request.get_json()
        
        # Expecting JSON like: {"meals": [ [34 features], [34 features] ]}
        meal_sequence = data.get('meals')
        
        if not meal_sequence or len(meal_sequence) != 2:
            return jsonify({"error": "Please provide exactly 2 meals."}), 400
            
        # Run the AI prediction
        prediction_result = predictor.predict_next_meal(meal_sequence)
        
        # Send both the numbers and the food name back to the website
        return jsonify({
            "status": "success",
            "food_name": prediction_result["recommendation"],
            "ideal_nutrition": prediction_result["vector"]
        })
        
    except Exception as e:
        import traceback
        traceback.print_exc() # This prints the exact error to your terminal
        return jsonify({"error": str(e)}), 500
    
@app.route('/api/search', methods=['GET'])
def search_food():
    query = request.args.get('q', '').lower()
    
    if len(query) < 2:
        return jsonify([]) 
        
    try:
        # Find text columns
        text_cols = predictor.food_db.select_dtypes(exclude=[np.number]).columns.tolist()
        
        if not text_cols:
            print("❌ ERROR: No text columns found in the database!")
            return jsonify([])
            
        # Try to find the actual Name column, otherwise default to the first text column
        name_col = next((col for col in text_cols if any(x in col.lower() for x in ['name', 'desc', 'food'])), text_cols[0])
        
        print(f"🔎 Searching for '{query}' inside column: '{name_col}'...")
        
        # Force the column to be strings, make it lowercase, and search
        search_series = predictor.food_db[name_col].astype(str).str.lower()
        matches = predictor.food_db[search_series.str.contains(query, na=False)]
        
        results = matches.head(10)[name_col].tolist()
        print(f"✅ Found {len(results)} matches!")
        
        return jsonify(results)
        
    except Exception as e:
        print("❌ Search error:", e)
        return jsonify([])

@app.route('/api/get_vector', methods=['GET'])
def get_vector():
    food_name = request.args.get('name', '')
    try:
        text_cols = predictor.food_db.select_dtypes(exclude=[np.number]).columns.tolist()
        name_col = next((col for col in text_cols if any(x in col.lower() for x in ['name', 'desc', 'food'])), text_cols[0])
        
        # Find the exact match (forcing string comparison)
        match = predictor.food_db[predictor.food_db[name_col].astype(str) == food_name]
        
        if not match.empty:
            vector = match[predictor.features].iloc[0].tolist()
            return jsonify({"status": "success", "vector": vector})
            
        return jsonify({"status": "error", "message": "Food not found"}), 404
        
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500


if __name__ == '__main__':
    print("Starting NutriSequence Server on port 5000...")
    app.run(debug=True, port=5000)