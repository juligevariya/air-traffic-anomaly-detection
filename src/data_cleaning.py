# =========================
# 1. Imports
# =========================
import pandas as pd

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

print("Initial rows:", len(df))
print(df.head())

# 3. Missing value analysis
# =========================
missing_percent = (df.isna().sum() / len(df)) * 100
print("\nMissing value percentage:")
print(missing_percent)

# =========================
# 4. Sort by aircraft and time
# =========================
df = df.sort_values(by=["icao24", "time"]).reset_index(drop=True)

# =========================
# 5. Drop non-usable rows
# =========================

# Drop rows without coordinates (no spatial meaning)
df = df.dropna(subset=["latitude", "longitude"])

# Drop rows where ALL motion features are missing
df = df.dropna(
    subset=["altitude", "velocity", "vertical_rate"],
    how="all"
)

print("Rows after cleaning:", len(df))
df.to_csv("air_traffic_clean.csv", index=False)
print("Cleaned data saved as air_traffic_clean.csv")