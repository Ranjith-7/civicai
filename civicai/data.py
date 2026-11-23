
import requests
import pandas as pd
import time
from pathlib import Path

API_URL = "https://data.cityofnewyork.us/resource/erm2-nwe9.json"

# Ten different complaint categories
categories = [
    "Sewer"
]

RECORDS_PER_CATEGORY = 1000

columns = [
    "unique_key",
    "created_date",
    "complaint_type",
    "descriptor",
    "agency",
    "agency_name",
    "status",
    "borough",
    "incident_zip",
    "latitude",
    "longitude"
]

all_data = []

for category in categories:

    print(f"\nDownloading: {category}")

    params = {
        "$limit": RECORDS_PER_CATEGORY,
        "$select": ",".join(columns),
        "$where": f"complaint_type = '{category}'",
        "$order": "created_date DESC"
    }

    try:
        response = requests.get(
            API_URL,
            params=params,
            timeout=120
        )

        response.raise_for_status()

        records = response.json()

        print(f"Downloaded: {len(records)}")

        all_data.extend(records)

        time.sleep(1)

    except requests.RequestException as e:
        print(f"Error downloading {category}: {e}")

# Convert to DataFrame
df = pd.DataFrame(all_data)

if df.empty:
    raise RuntimeError("No records downloaded. Check API access.")

# Remove duplicate records
df = df.drop_duplicates(subset=["unique_key"])

# Save dataset
output_dir = Path("data/raw")
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "sewer_category_complaints.csv"

df.to_csv(output_path, index=False)

print("\n========== DOWNLOAD SUMMARY ==========")

print("Total records:", len(df))
print("Total categories:", df["complaint_type"].nunique())

print("\nCategory distribution:")
print(df["complaint_type"].value_counts())

print("\nSaved:", output_path)
