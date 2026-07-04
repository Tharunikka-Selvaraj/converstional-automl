"""
services/explain.py

Explainability module using:
- SHAP values
- Feature importance
- Model interpretation
"""

import numpy as np
import pandas as pd

import shap


class ModelExplainer:

    def __init__(self, model, feature_names=None):
        self.model = model
        self.feature_names = feature_names

    # -----------------------------
    # Feature Importance (Tree Models)
    # -----------------------------
    def feature_importance(self):

        if hasattr(self.model, "feature_importances_"):

            importance = self.model.feature_importances_

            return pd.DataFrame({
                "feature": self.feature_names if self.feature_names else range(len(importance)),
                "importance": importance
            }).sort_values(by="importance", ascending=False)

        return None

    # -----------------------------
    # SHAP Explainer
    # -----------------------------
    def shap_values(self, X):

        try:

            explainer = shap.Explainer(self.model, X)

            shap_values = explainer(X)

            return shap_values

        except Exception:
            return None

    # -----------------------------
    # SHAP Summary (numeric output only)
    # -----------------------------
    def shap_summary(self, X):

        shap_values = self.shap_values(X)

        if shap_values is None:
            return None

        mean_importance = np.abs(shap_values.values).mean(axis=0)

        return pd.DataFrame({
            "feature": self.feature_names if self.feature_names else range(len(mean_importance)),
            "shap_importance": mean_importance
        }).sort_values(by="shap_importance", ascending=False)

    # -----------------------------
    # Local Explanation (single prediction)
    # -----------------------------
    def explain_instance(self, X_row):

        try:

            explainer = shap.Explainer(self.model, X_row)

            shap_values = explainer(X_row)

            return shap_values[0]

        except Exception:
            return None
