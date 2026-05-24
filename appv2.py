from flask import Flask, request, jsonify
import pickle
import pandas as pd
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

REQUIRED_COLUMNS = [
    "area",
    "bedrooms",
    "bathrooms",
    "age",
    "location",
    "education_score",
    "healthcare_score",
    "shopping_score",
    "transport_score",
    "employment_score",
    "govt_security_score",
    "infrastructure_score"
]

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(force=True)
    print("DATA RECEIVED:", data)

    # Validate input
    missing = [col for col in REQUIRED_COLUMNS if col not in data]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    input_df = pd.DataFrame([{col: data[col] for col in REQUIRED_COLUMNS}])

    prediction = model.predict(input_df)[0]

    print("PREDICTED PRICE:", float(prediction))

    return jsonify({"predicted_price": float(prediction)})

if __name__ == "__main__":
    app.run(debug=True)