"""
services/preprocessing.py

Clean and stable preprocessing module for ML pipeline.
"""

import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, PolynomialFeatures


class DataPreprocessor:

    def __init__(self, dataframe: pd.DataFrame):
        self.df = dataframe.copy()

    # -------------------------
    # Feature engineering
    # -------------------------
    def engineer_features(self):
        if "Age" in self.df.columns and "Annual Income (k$)" in self.df.columns:
            income_col = "Annual Income (k$)"
            self.df["Age_x_Income"] = self.df["Age"] * self.df[income_col]
            self.df["Age_sq"] = self.df["Age"] ** 2
            self.df["Income_sq"] = self.df[income_col] ** 2
            self.df["Age_over_Income"] = self.df["Age"] / (self.df[income_col] + 1)
            self.df["Income_per_Age"] = self.df[income_col] / (self.df["Age"] + 1)
            self.df["Age_group"] = pd.cut(
                self.df["Age"],
                bins=[17, 25, 35, 45, 55, 65, 100],
                labels=False,
                include_lowest=True,
            )
            self.df["Income_group"] = pd.cut(
                self.df[income_col],
                bins=[0, 30, 50, 70, 100, 150],
                labels=False,
                include_lowest=True,
            )
            from sklearn.cluster import KMeans
            self.df["Income_Age_cluster"] = KMeans(
                n_clusters=4,
                random_state=42,
                n_init=10
            ).fit_predict(self.df[["Age", income_col]])
            self.df["Age_group"] = pd.cut(
                self.df["Age"],
                bins=[17, 25, 35, 45, 55, 65, 100],
                labels=False,
                include_lowest=True,
            )
            self.df["Income_group"] = pd.cut(
                self.df[income_col],
                bins=[0, 30, 50, 70, 100, 150],
                labels=False,
                include_lowest=True,
            )

    # -------------------------
    # Split features & target
    # -------------------------
    def split(self, target_column: str):

        if target_column not in self.df.columns:
            raise ValueError(
                f"Target column '{target_column}' not found. Available columns: {list(self.df.columns)}"
            )

        id_cols = [col for col in self.df.columns if "id" in col.lower() and col != target_column]

        X = self.df.drop(columns=[target_column] + id_cols)
        y = self.df[target_column]

        return X, y

    # -------------------------
    # Build preprocessing pipeline
    # -------------------------
    def build_pipeline(self, X):

        num_cols = list(X.select_dtypes(include=np.number).columns)
        cat_cols = list(X.select_dtypes(include=["object", "category", "bool"]).columns)

        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])

        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])

        preprocessor = ColumnTransformer([
            ("num", numeric_pipeline, num_cols),
            ("cat", categorical_pipeline, cat_cols)
        ])

        return preprocessor

    # -------------------------
    # Full preprocessing flow
    # -------------------------
    def preprocess(self, target_column: str, test_size=0.2, random_state=42):

        # Engineer extra features
        self.engineer_features()

        # Split data
        X, y = self.split(target_column)

        # Train-test split
        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state
        )

        # Build pipeline
        pipeline = self.build_pipeline(X_train)

        # Transform
        X_train = pipeline.fit_transform(X_train)
        X_test = pipeline.transform(X_test)

        return X_train, X_test, y_train, y_test, pipeline


# -------------------------
# Helper function used by ml_pipeline.py
# -------------------------
def preprocess_data(df: pd.DataFrame, target_column: str):

    processor = DataPreprocessor(df)

    return processor.preprocess(target_column)
