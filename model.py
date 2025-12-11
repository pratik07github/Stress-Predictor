import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
import pickle

CSV_PATH = "stress.csv - mental_health_stress_dataset_.csv"
SCALER_PATH = "scaler.pkl"
MODEL_PATH = "model.pkl"
RANDOM_STATE = 42

# Load CSV
df = pd.read_csv(CSV_PATH)

# Split features + target
X = df.drop(columns=["stress_score"])
y = df["stress_score"].values

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_STATE
)

# Scaling
scaler = MinMaxScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Save scaler
with open(SCALER_PATH, "wb") as f:
    pickle.dump(scaler, f)

# ML Model (no deep learning)
model = RandomForestRegressor(
    n_estimators=300,
    max_depth=12,
    random_state=RANDOM_STATE
)

# Train
model.fit(X_train_scaled, y_train)

# Save trained ML model
with open(MODEL_PATH, "wb") as f:
    pickle.dump(model, f)

# Evaluate
y_pred = model.predict(X_test_scaled)

print("MAE:", mean_absolute_error(y_test, y_pred))
print("RMSE:", np.sqrt(mean_squared_error(y_test, y_pred)))
print("R2:", r2_score(y_test, y_pred))
