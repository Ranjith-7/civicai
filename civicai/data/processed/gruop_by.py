from pathlib import Path
import pandas as pd

data = pd.read_csv(Path(__file__).resolve().parent / "cleaned_complaints.csv")

print(
    data.groupby("complaint_type")["descriptor"]
      .value_counts()
      .groupby(level=0)
      .head(5)
)

print(
    data[["complaint_type", "descriptor"]]
    .sample(20, random_state=42)
    .to_string(index=False)
)