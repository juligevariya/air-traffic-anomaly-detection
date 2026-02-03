import pandas as pd
import glob
import boto3

# path to your CSV files
path = r"D:\Juli\self-study\Data Science\air_traffic_project\data\*.csv"

# get all csv files
all_files = glob.glob(path)
print("Number of files:", len(all_files))


# read and merge
df_list = []
for file in all_files:
    temp = pd.read_csv(file)
    df_list.append(temp)

df = pd.concat(df_list, ignore_index=True)

print("Total rows:", len(df))

df.head()

df = df.rename(columns={
    "lat": "latitude",
    "lon": "longitude",
    "geoaltitude": "altitude",
    "vertrate": "vertical_rate",
})

df = df[
    [
        "icao24",
        "time",
        "latitude",
        "longitude",
        "altitude",
        "velocity",
        "vertical_rate"
    ]
]

df.to_csv("air_traffic_clean.csv", index=False)
df_final = pd.read_csv("s3://air-traffic-project/air_traffic_clean.csv")


s3 = boto3.client("s3") 
bucket_name = "air-traffic-project"
file_key = "air_traffic_clean.csv"
csv_obj = s3.get_object(Bucket=bucket_name, Key=file_key)
