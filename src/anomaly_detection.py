# =========================
# 1. Imports
# =========================
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
import joblib

# =========================
# 2. Load data from S3
# =========================
BUCKET_NAME = "air-traffic-project"
FILE_KEY = "air_traffic_clean.csv"
REGION = "eu-north-1"

df = pd.read_csv(
    f"s3://{BUCKET_NAME}/{FILE_KEY}",
    storage_options={"client_kwargs": {"region_name": REGION}}
)

# =========================
# 3. Interpolate motion features per aircraft
# =========================
motion_cols = ["altitude", "velocity", "vertical_rate"]

for col in motion_cols:
    df[col] = df.groupby("icao24")[col].transform(
        lambda g: g.interpolate(method="linear", limit_direction="both")
    )

# =========================
# 4. Feature selection
# =========================
features = df[
    ["latitude", "longitude", "altitude", "velocity", "vertical_rate"]
]

# =========================
# 5. Train / Test split (avoid leakage)
# =========================
X_train, X_test = train_test_split(
    features,
    test_size=0.2,
    random_state=42
)

# =========================
# 6. Feature scaling
# =========================
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# =========================
# 7. Train Isolation Forest
# =========================
model = IsolationForest(
    n_estimators=100,
    max_samples=100_000,   # scalable for large dataset
    contamination=0.01,    # assume ~1% anomalies
    random_state=42,
    n_jobs=-1
)

model.fit(X_train_scaled)

# =========================
# 8. Predict anomalies
# =========================
df.loc[X_test.index, "anomaly_score"] = model.decision_function(X_test_scaled)
df.loc[X_test.index, "anomaly"] = model.predict(X_test_scaled)

# Convert labels: -1 → anomaly, 1 → normal
df["anomaly"] = df["anomaly"].map({1: 0, -1: 1})

print("Total anomalies detected:", df["anomaly"].sum())

# =========================
# 9. Save model & scaler (MLOps touch)
# =========================
joblib.dump(model, "isolation_forest_model.joblib")
joblib.dump(scaler, "scaler.joblib")

print("Model and scaler saved locally")
