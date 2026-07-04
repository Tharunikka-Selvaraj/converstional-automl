"""
services/model_io.py

Model persistence utilities:
- Save model
- Load model
- Save preprocessing pipeline
"""

import joblib
import os


class ModelIO:

    def __init__(self, path="models"):
        self.path = path
        os.makedirs(self.path, exist_ok=True)

    # -----------------------------
    # Save Model
    # -----------------------------
    def save_model(self, model, name="model.pkl"):
        file_path = os.path.join(self.path, name)
        joblib.dump(model, file_path)
        return file_path

    # -----------------------------
    # Load Model
    # -----------------------------
    def load_model(self, name="model.pkl"):
        file_path = os.path.join(self.path, name)
        return joblib.load(file_path)

    # -----------------------------
    # Save Pipeline
    # -----------------------------
    def save_pipeline(self, pipeline, name="pipeline.pkl"):
        file_path = os.path.join(self.path, name)
        joblib.dump(pipeline, file_path)
        return file_path

    # -----------------------------
    # Load Pipeline
    # -----------------------------
    def load_pipeline(self, name="pipeline.pkl"):
        file_path = os.path.join(self.path, name)
        return joblib.load(file_path)
