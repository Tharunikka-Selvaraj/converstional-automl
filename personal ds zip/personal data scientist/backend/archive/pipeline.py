from dotenv import load_dotenv
import google.generativeai as genai
import pandas as pd
import json
import os
from e2b import Sandbox

# ==========================
# Load Environment Variables
# ==========================
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
E2B_API_KEY = os.getenv("E2B_API_KEY")

# ==========================
# Gemini Setup
# ==========================
genai.configure(api_key=GEMINI_API_KEY)

model = genai.GenerativeModel("gemini-2.5-flash")

# ==========================
# Load Dataset
# ==========================
df = pd.read_csv("customer.csv")

print("\nDataset Columns:")
print(df.columns.tolist())

# ==========================
# User Query
# ==========================
query = input("\nAsk a data science question: ")

# ==========================
# Detect ML Task
# ==========================
task_prompt = f"""
You are a machine learning task classifier.

Possible values:
classification
regression
clustering
timeseries

User Request:
{query}

Return ONLY valid JSON.

Example:
{{"ml_task":"classification"}}
"""

task_response = model.generate_content(task_prompt)

task_result = task_response.text.strip()
task_result = task_result.replace("```json", "").replace("```", "").strip()

task = json.loads(task_result)

print("\nDetected Task:", task["ml_task"])

# ==========================
# Detect Target Column
# ==========================
target_prompt = f"""
You are a target column detector.

Dataset Columns:
{df.columns.tolist()}

User Goal:
{query}

Return ONLY valid JSON.

Example:
{{"target_column":"Churn"}}
"""

target_response = model.generate_content(target_prompt)

target_result = target_response.text.strip()
target_result = target_result.replace("```json", "").replace("```", "").strip()

target_data = json.loads(target_result)

target_column = target_data["target_column"]

print("Target Column:", target_column)

# ==========================
# Feature Selection
# ==========================
feature_columns = [
    col for col in df.columns
    if col != target_column
]

print("Feature Columns:", feature_columns)

# ==========================
# E2B Setup
# ==========================
os.environ["E2B_API_KEY"] = E2B_API_KEY

sandbox = Sandbox.create()

print("Sandbox ID:", sandbox.sandbox_id)

sandbox.commands.run(
    "pip install pandas scikit-learn"
)

with open("customer.csv", "rb") as f:
    sandbox.files.write(
        "/tmp/customer.csv",
        f.read()
    )

# ==========================
# Classification Workflow
# ==========================
if task["ml_task"] == "classification":

    code = f"""
python -c "
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv('/tmp/customer.csv')

X = df[{feature_columns}]
y = df['{target_column}']

model = RandomForestClassifier()
model.fit(X,y)

print('Accuracy:', model.score(X,y))
"
"""

# ==========================
# Regression Workflow
# ==========================
elif task["ml_task"] == "regression":

    code = f"""
python -c "
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

df = pd.read_csv('/tmp/customer.csv')

X = df[{feature_columns}]
y = df['{target_column}']

model = RandomForestRegressor()
model.fit(X,y)

print('R2 Score:', model.score(X,y))
"
"""

# ==========================
# Clustering Workflow
# ==========================
elif task["ml_task"] == "clustering":

    code = f"""
python -c "
import pandas as pd
from sklearn.cluster import KMeans

df = pd.read_csv('/tmp/customer.csv')

X = df[{feature_columns}]

model = KMeans(n_clusters=2, random_state=42)
model.fit(X)

print('Clusters Created:', len(set(model.labels_)))
"
"""

else:
    code = """
python -c "
print('Time Series workflow selected')
"
"""

result = sandbox.commands.run(code)

print("\n=== RESULT ===")
print(result.stdout)