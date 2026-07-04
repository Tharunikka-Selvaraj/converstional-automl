import os
from e2b import Sandbox

os.environ["E2B_API_KEY"] = "e2b_82318b7d4394da93b2714f757ca283f8c30e7e4a"

sandbox = Sandbox.create()

print("Sandbox ID:", sandbox.sandbox_id)

# Install ML libraries
sandbox.commands.run(
    "pip install pandas scikit-learn"
)

# Upload dataset
with open("customer.csv", "rb") as f:
    sandbox.files.write(
        "/tmp/customer.csv",
        f.read()
    )

print("Dataset uploaded!")

# Train model
result = sandbox.commands.run(
    """
python -c "
import pandas as pd

from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv('/tmp/customer.csv')

X = df[['Age','Income']]
y = df['Churn']

model = RandomForestClassifier()

model.fit(X,y)

score = model.score(X,y)

print('Accuracy:', score)
"
"""
)

print(result.stdout)