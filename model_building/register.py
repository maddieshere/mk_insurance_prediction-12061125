import pandas as pd

RAW_PATH = "data/insurance.csv"

df = pd.read_csv(RAW_PATH)

expected_columns = [
    "age", "sex", "bmi", "children",
    "smoker", "region", "charges"
]

missing = [col for col in expected_columns if col not in df.columns]

if missing:
  raise ValueError(f"Dataset is missing expected columns: {missing}")

print("Dataset registered successfully")
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
# print("Failure distribution:")
# print(df["failure"].value_counts())
