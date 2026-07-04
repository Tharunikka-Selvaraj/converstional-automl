import pandas as pd

# Load Dataset
df = pd.read_csv("customer.csv")

# Target Column
target_column = "Churn"

# Feature Columns
feature_columns = [
    col for col in df.columns
    if col != target_column
]

print("Target Column:")
print(target_column)

print("\nFeature Columns:")
print(feature_columns)

X = df[feature_columns]
y = df[target_column]

print("\nX Shape:", X.shape)
print("y Shape:", y.shape)