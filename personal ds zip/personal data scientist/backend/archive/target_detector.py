import pandas as pd
import google.generativeai as genai
from dotenv import load_dotenv
import os
import json

# ==========================
# Load API Key
# ==========================
load_dotenv()

genai.configure(
    api_key=os.getenv("GEMINI_API_KEY")
)

model = genai.GenerativeModel("gemini-2.5-flash")

# ==========================
# Load Dataset
# ==========================
df = pd.read_csv("customer.csv")

columns = df.columns.tolist()

print("Columns Found:")
print(columns)

# ==========================
# Ask User Goal
# ==========================
query = input("\nWhat do you want to predict? ")

prompt = f"""
You are a target column detector.

Dataset Columns:
{columns}

User Goal:
{query}

Return ONLY valid JSON.

Example:
{{"target_column":"Churn"}}
"""

response = model.generate_content(prompt)

result = response.text.strip()
result = result.replace("```json", "").replace("```", "").strip()

data = json.loads(result)

print("\nDetected Target Column:")
print(data["target_column"])