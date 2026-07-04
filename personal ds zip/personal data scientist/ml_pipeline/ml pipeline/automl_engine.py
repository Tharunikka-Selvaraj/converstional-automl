"""
services/automl_engine.py

AutoML engine:
- Tries multiple ML models
- Uses cross-validation
- Selects best model automatically
"""

import numpy as np

from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.svm import SVC, SVR


class AutoMLEngine:

    def __init__(self, task: str):
        self.task = task
        self.best_model = None
        self.best_score = -np.inf
        self.results = {}

    # -----------------------------
    # Model Pool
    # -----------------------------
    def get_models(self):

        if self.task == "classification":

            return {
                "log_reg": LogisticRegression(max_iter=1000),
                "random_forest": RandomForestClassifier(n_estimators=100),
                "decision_tree": DecisionTreeClassifier(),
                "svm": SVC(probability=True)
            }

        elif self.task == "regression":

            return {
                "linear": LinearRegression(),
                "random_forest": RandomForestRegressor(n_estimators=100),
                "decision_tree": DecisionTreeRegressor(),
                "svr": SVR()
            }

        else:
            raise ValueError("AutoML supports only classification/regression")

    # -----------------------------
    # Fit + Compare Models
    # -----------------------------
    def fit(self, X, y):

        models = self.get_models()

        scoring = "accuracy" if self.task == "classification" else "r2"

        for name, model in models.items():

            scores = cross_val_score(
                model,
                X,
                y,
                cv=3,
                scoring=scoring
            )

            mean_score = np.mean(scores)

            self.results[name] = float(mean_score)

            if mean_score > self.best_score:
                self.best_score = mean_score
                self.best_model = model

        # Train best model fully
        self.best_model.fit(X, y)

        return self.best_model

    # -----------------------------
    # Summary Report
    # -----------------------------
    def summary(self):

        return {
            "best_model": type(self.best_model).__name__,
            "best_score": self.best_score,
            "all_models_score": self.results
        }
