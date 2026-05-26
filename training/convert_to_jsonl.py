import pandas as pd
import json
from pathlib import Path

INPUT_FILE = "data/raw/promotion_effectiveness_dataset.xlsx"
OUTPUT_FILE = "data/jsonl/train.jsonl"

# Read Excel
df = pd.read_excel(INPUT_FILE)

print("Columns:")
print(df.columns.tolist())

# Create output directory
Path("data/jsonl").mkdir(parents=True, exist_ok=True)

with open(OUTPUT_FILE, "w") as f:
    for _, row in df.iterrows():

        prompt = f"""
Employee Performance Data:
Department: {row.get('Department', '')}
Region: {row.get('Region', '')}
Sales: {row.get('Sales', '')}
Customer Satisfaction: {row.get('Customer_Satisfaction', '')}
Tenure: {row.get('Tenure', '')}

Should this promotion campaign be successful?
Explain reasoning.
"""

        response = str(row.get("Promotion_Outcome", "Unknown"))

        sample = {
            "text": f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n{response}<end_of_turn>"
        }

        f.write(json.dumps(sample) + "\n")

print(f"JSONL saved to {OUTPUT_FILE}")