import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load dataset
data = pd.read_csv("heart.csv")

# Convert text values to numbers
data["sex"] = data["sex"].map({"Male":1, "Female":0})
data["chest_pain_type"] = data["chest_pain_type"].astype("category").cat.codes

# Select only features we want to use
features = [
    "age",
    "sex",
    "chest_pain_type",
    "resting_blood_pressure",
    "cholestoral"
]

X = data[features]
y = data["target"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Save model
joblib.dump(model, "model.pkl")

print("Model trained successfully")