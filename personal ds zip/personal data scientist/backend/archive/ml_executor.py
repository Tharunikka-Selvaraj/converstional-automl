from dotenv import load_dotenv
import google.generativeai as genai
import json
import os
from e2b import Sandbox

# ==========================
# Load Environment Variables
# ==========================
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
E2B_API_KEY = os.getenv("E2B_API_KEY")

print("Gemini Key Loaded:", bool(GEMINI_API_KEY))
print("E2B Key Loaded:", bool(E2B_API_KEY))

# ==========================
# Gemini Setup
# ==========================
genai.configure(
    api_key=GEMINI_API_KEY
)

model = genai.GenerativeModel("gemini-2.5-flash")

# ==========================
# Function to choose ML code
# ==========================
def get_model_code(task_type):

    if task_type == "classification":
        return """
python -c "
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv('/tmp/customer.csv')

X = df[['Age','Income']]
y = df['Churn']

model = RandomForestClassifier()

model.fit(X,y)

print('Accuracy:', model.score(X,y))
"
"""

    elif task_type == "regression":
        return """
python -c "
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

df = pd.read_csv('/tmp/customer.csv')

X = df[['Age']]
y = df['Income']

model = RandomForestRegressor()

model.fit(X,y)

print('R2 Score:', model.score(X,y))
"
"""

    elif task_type == "clustering":
        return """
python -c "
import pandas as pd
from sklearn.cluster import KMeans

df = pd.read_csv('/tmp/customer.csv')

X = df[['Age','Income']]

model = KMeans(n_clusters=2, random_state=42)

model.fit(X)

print('Clusters Created:', len(set(model.labels_)))
"
"""

    elif task_type == "timeseries":
        return """
python -c "
print('Time Series workflow selected')
"
"""

# ==========================
# User Query
# ==========================
query = input("Ask a data science question: ")

prompt = f'''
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
'''

response = model.generate_content(prompt)

result = response.text.strip()
result = result.replace("```json", "").replace("```", "").strip()

task = json.loads(result)

print("Detected Task:", task["ml_task"])

# ==========================
# E2B Setup
# ==========================
os.environ["E2B_API_KEY"] = E2B_API_KEY

sandbox = Sandbox.create()

print("Sandbox ID:", sandbox.sandbox_id)

# ==========================
# Install Required Packages
# ==========================
sandbox.commands.run(
    "pip install pandas scikit-learn"
)

# ==========================
# Upload CSV File
# ==========================
with open("customer.csv", "rb") as f:
    sandbox.files.write(
        "/tmp/customer.csv",
        f.read()
    )

# ==========================
# Run ML Code
# ==========================
code = get_model_code(task["ml_task"])

result = sandbox.commands.run(code)

print(result.stdout)