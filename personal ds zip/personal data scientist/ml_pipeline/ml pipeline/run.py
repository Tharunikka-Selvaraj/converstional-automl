import os
import pandas as pd

from ml_pipeline import MLPipeline
from agent import ReActAgent


BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def is_datetime_column(series):
    if pd.api.types.is_datetime64_any_dtype(series):
        return True

    if pd.api.types.is_string_dtype(series) or series.dtype == object:
        try:
            parsed = pd.to_datetime(series, errors="coerce")
            return parsed.notna().sum() >= len(series) * 0.9
        except Exception:
            return False

    return False


def detect_target_column(df):
    """
    Automatically detect the most suitable target column.
    """

    id_cols = [col for col in df.columns if "id" in col.lower()]
    candidates = [col for col in df.columns if col not in id_cols]

    if not candidates:
        return df.columns[-1]

    preferred_keywords = ["target", "label", "churn", "isholiday", "holiday", "sale", "revenue", "amount", "price", "score"]
    for col in candidates:
        if any(keyword in col.lower() for keyword in preferred_keywords):
            if not is_datetime_column(df[col]):
                return col

    for col in candidates:
        if is_datetime_column(df[col]):
            continue

        if df[col].dtype == bool:
            return col

        if df[col].nunique() <= 2:
            return col

    for col in candidates:
        if is_datetime_column(df[col]):
            continue

        if df[col].nunique() <= 10:
            return col

    for col in reversed(candidates):
        if not is_datetime_column(df[col]):
            return col

    return candidates[-1]


def run_pipeline(csv_path):
    """
    Main function used by local execution, API and E2B.
    """

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)

    target_column = detect_target_column(df)

    pipeline = MLPipeline(df, target_column)

    agent = ReActAgent(pipeline)

    result, report = agent.run(df, target_column)

    return {
        "dataset_shape": df.shape,
        "columns": list(df.columns),
        "target_column": target_column,
        "evaluation": result,
        "automl_report": report,
    }


if __name__ == "__main__":

    print("\n📂 Available files:")

    print(os.listdir(BASE_DIR))

    csv_file = input("\nEnter CSV file name: ")

    csv_path = os.path.join(BASE_DIR, csv_file)

    output = run_pipeline(csv_path)

    print("\nDataset Shape:")
    print(output["dataset_shape"])

    print("\nColumns:")
    print(output["columns"])

    print("\nTarget Column:")
    print(output["target_column"])

    print("\nEvaluation:")
    print(output["evaluation"])

    print("\nAutoML Report:")
    print(output["automl_report"])
