"""
services/profiler.py

Dataset profiling module.
"""

from typing import Dict, Any, List
import pandas as pd
import numpy as np


class DatasetProfiler:
    def __init__(self, dataframe: pd.DataFrame):
        self.df = dataframe.copy()

    # -----------------------------
    # Basic Dataset Information
    # -----------------------------
    def basic_info(self) -> Dict[str, Any]:
        return {
            "rows": self.df.shape[0],
            "columns": self.df.shape[1],
            "column_names": list(self.df.columns)
        }

    # -----------------------------
    # Missing Values
    # -----------------------------
    def missing_values(self) -> Dict[str, int]:
        return self.df.isnull().sum().to_dict()

    # -----------------------------
    # Duplicate Rows
    # -----------------------------
    def duplicate_rows(self) -> int:
        return int(self.df.duplicated().sum())

    # -----------------------------
    # Data Types
    # -----------------------------
    def data_types(self) -> Dict[str, str]:
        return {
            col: str(dtype)
            for col, dtype in self.df.dtypes.items()
        }

    # -----------------------------
    # Numerical Columns
    # -----------------------------
    def numerical_columns(self) -> List[str]:
        return list(
            self.df.select_dtypes(include=np.number).columns
        )

    # -----------------------------
    # Categorical Columns
    # -----------------------------
    def categorical_columns(self) -> List[str]:
        return list(
            self.df.select_dtypes(
                include=["object", "category", "bool"]
            ).columns
        )

    # -----------------------------
    # Datetime Columns
    # -----------------------------
    def datetime_columns(self) -> List[str]:

        date_cols = []

        for col in self.df.columns:

            if pd.api.types.is_datetime64_any_dtype(self.df[col]):
                date_cols.append(col)
                continue

            if self.df[col].dtype == object:

                try:
                    pd.to_datetime(
                        self.df[col],
                        errors="raise"
                    )
                    date_cols.append(col)

                except Exception:
                    pass

        return date_cols

    # -----------------------------
    # Suggest Target Columns
    # -----------------------------
    def target_suggestions(self) -> List[str]:

        candidates = []

        for col in self.df.columns:

            if self.df[col].nunique() > 1:
                candidates.append(col)

        return candidates

    # -----------------------------
    # Automatic Task Detection
    # -----------------------------
    def detect_task(self) -> str:

        if len(self.datetime_columns()) > 0:
            return "time_series"

        if self.df.shape[1] <= 1:
            return "clustering"

        target = self.df.iloc[:, -1]

        if pd.api.types.is_numeric_dtype(target):

            if target.nunique() > 20:
                return "regression"

            return "classification"

        return "classification"

    # -----------------------------
    # Generate Complete Profile
    # -----------------------------
    def generate_profile(self) -> Dict[str, Any]:

        return {

            "rows": self.df.shape[0],

            "columns": self.df.shape[1],

            "column_names": list(self.df.columns),

            "missing_values": self.missing_values(),

            "duplicate_rows": self.duplicate_rows(),

            "data_types": self.data_types(),

            "numerical_columns": self.numerical_columns(),

            "categorical_columns": self.categorical_columns(),

            "datetime_columns": self.datetime_columns(),

            "target_suggestions": self.target_suggestions(),

            "predicted_task": self.detect_task()

        }


def profile_dataset(df: pd.DataFrame) -> Dict[str, Any]:
    """
    Main function used by the backend.
    """
    profiler = DatasetProfiler(df)
    return profiler.generate_profile()
