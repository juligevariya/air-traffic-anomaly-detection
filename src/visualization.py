# =========================
# 1. Imports
# =========================
import pandas as pd
import matplotlib.pyplot as plt
import folium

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
# 3. Visualization: Altitude vs Velocity
# =========================
plt.figure(figsize=(10, 6))
plt.scatter(
    df["velocity"],
    df["altitude"],
    c=df["anomaly"],
    cmap="coolwarm",
    s=1
)
plt.xlabel("Velocity")
plt.ylabel("Altitude")
plt.title("Air Traffic Anomaly Detection")
plt.tight_layout()
plt.show()

# =========================
# 4. Map visualization (sample for performance)
# =========================
df_map = df.sample(5000, random_state=42)

m = folium.Map(location=[50, 10], zoom_start=4)

for _, row in df_map.iterrows():
    color = "red" if row["anomaly"] == 1 else "blue"
    folium.CircleMarker(
        location=[row["latitude"], row["longitude"]],
        radius=1,
        color=color,
        fill=True,
        fill_opacity=0.6
    ).add_to(m)

m.save("air_traffic_anomaly_map.html")
print("Map saved as air_traffic_anomaly_map.html")
