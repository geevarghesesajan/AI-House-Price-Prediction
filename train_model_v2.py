import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor

print("🔹 Loading dataset...")
data = pd.read_csv("newdataset.csv")

# 🔐 EXACT feature list (LOCKED)
FEATURES = [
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

TARGET = "price"

X = data[FEATURES]
y = data[TARGET]

# Categorical
categorical_features = ["location"]
numerical_features = [col for col in FEATURES if col != "location"]

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
        ("num", "passthrough", numerical_features)
    ]
)

model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=200,
            random_state=42
        ))
    ]
)

print("🔹 Training model...")
model.fit(X, y)

with open("model.pkl", "wb") as f:
    pickle.dump(model, f)

print("✅ Model trained and saved as model.pkl")