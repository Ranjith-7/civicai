
from pathlib import Path

import pandas as pd

DATA_DIR = Path(__file__).resolve().parent / "data"

df = pd.read_csv(
    DATA_DIR / "raw" / "multi_category_complaints.csv"
)

print("Original shape:", df.shape)

df = df.drop_duplicates(
    subset=["unique_key"]
)


df = df.dropna(
    subset=["complaint_type"]
)

df["descriptor"] = (
    df["descriptor"]
    .fillna("Unknown")
    .str.strip()
)

df["complaint_type"] = (
    df["complaint_type"]
    .str.strip()
)

df["created_date"] = pd.to_datetime(
    df["created_date"],
    errors="coerce"
)

print("\nMissing values:")
print(df.isnull().sum())

print("\nCategory distribution:")
print(df["complaint_type"].value_counts())


output_path = DATA_DIR / "processed" / "cleaned_complaints.csv"
output_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output_path, index=False)

print("\nCleaned dataset:", df.shape)
print("Saved:", output_path)