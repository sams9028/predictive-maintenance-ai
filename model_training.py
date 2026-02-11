import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib

# Create synthetic dataset
np.random.seed(42)

data_size = 200

temperature = np.random.normal(70, 10, data_size)
vibration = np.random.normal(5, 1.5, data_size)
pressure = np.random.normal(30, 5, data_size)

# Failure condition (simple rule-based for demo)
failure = (temperature > 85) | (vibration > 7) | (pressure > 40)
failure = failure.astype(int)

# Create DataFrame
df = pd.DataFrame({
    "temperature": temperature,
    "vibration": vibration,
    "pressure": pressure,
    "failure": failure
})

# Split data
X = df[["temperature", "vibration", "pressure"]]
y = df["failure"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Train model
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)
print("Model Accuracy:", accuracy)

# Save model
joblib.dump(model, "model.pkl")
print("Model saved successfully!")

# Plot
plt.scatter(df["temperature"], df["vibration"], c=df["failure"])
plt.xlabel("Temperature")
plt.ylabel("Vibration")
plt.title("Predictive Maintenance Data")
plt.show()
