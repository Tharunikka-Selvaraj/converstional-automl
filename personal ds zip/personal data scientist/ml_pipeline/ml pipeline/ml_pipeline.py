import numpy as np
from sklearn.linear_model import LogisticRegression, LinearRegression, RidgeCV
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
)
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.model_selection import cross_val_score, KFold, StratifiedKFold

from sklearn.metrics import accuracy_score, r2_score
from preprocessing import preprocess_data

import warnings
warnings.filterwarnings("ignore")


class MLPipeline:

    def __init__(self, df, target_column=None):
        self.df = df
        self.target_column = target_column

        self.model = None
        self.best_model_name = None
        self.best_score = None
        self.task = None

        self.X_train = None
        self.y_train = None
        self.X_test = None
        self.y_test = None
        self.cv_score = None


    # -------------------------
    # TASK DETECTION
    # -------------------------
    def detect_task(self, y):

        if self.target_column is None:
            return "clustering"

        if y is not None and y.nunique() <= 20:
            return "classification"

        return "regression"


    # -------------------------
    # PREPROCESS
    # -------------------------
    def prepare_data(self):

        if self.target_column is None:
            X_train, X_test, _, _, pipeline = preprocess_data(
                self.df,
                self.df.columns[0]
            )
            return X_train, X_test, None, None, pipeline

        return preprocess_data(self.df, self.target_column)


    # -------------------------
    # TRAIN (FAST AUTO ML)
    # -------------------------
    def train(self):

        X_train, X_test, y_train, y_test, _ = self.prepare_data()

        self.task = self.detect_task(y_train)

        self.X_train = X_train
        self.y_train = y_train

        # ---------------- CLUSTERING ----------------
        if self.task == "clustering":

            from sklearn.cluster import KMeans

            model = KMeans(n_clusters=3, random_state=42, n_init=10)
            model.fit(X_train)

            self.model = model
            self.best_model_name = "KMeans"
            self.best_score = model.inertia_

            return


        # ---------------- MODELS ----------------
        if self.task == "classification":

            models = {
                "LogisticRegression": LogisticRegression(max_iter=500),
                "DecisionTree": DecisionTreeClassifier(max_depth=5),
                "RandomForest": RandomForestClassifier(
                    n_estimators=100,
                    max_depth=7,
                    random_state=42
                ),
                "GradientBoosting": GradientBoostingClassifier(random_state=42),
                "NeuralNetwork": MLPClassifier(
                    hidden_layer_sizes=(32,),
                    max_iter=300
                )
            }

        else:

            models = {
                "LinearRegression": LinearRegression(),
                "RidgeCV": RidgeCV(alphas=[0.1, 1.0, 10.0]),
                "DecisionTree": DecisionTreeRegressor(max_depth=7),
                "RandomForest": RandomForestRegressor(
                    n_estimators=300,
                    max_depth=12,
                    min_samples_leaf=4,
                    random_state=42
                ),
                "GradientBoosting": GradientBoostingRegressor(
                    n_estimators=200,
                    max_depth=6,
                    learning_rate=0.1,
                    random_state=42
                ),
                "HistGradientBoosting": HistGradientBoostingRegressor(
                    max_iter=300,
                    learning_rate=0.1,
                    max_leaf_nodes=32,
                    random_state=42
                ),
                "NeuralNetwork": MLPRegressor(
                    hidden_layer_sizes=(64, 32),
                    max_iter=400
                )
            }


        # ---------------- TRAIN LOOP (SAFE + FAST) ----------------
        best_score = -np.inf
        best_model = None
        best_name = ""
        scoring = "accuracy" if self.task == "classification" else "r2"

        n_splits = min(5, len(y_train))
        if n_splits < 2:
            n_splits = 2

        if self.task == "classification":
            min_class_count = int(y_train.value_counts().min())
            if n_splits > min_class_count:
                n_splits = min(min_class_count, len(y_train))
                if n_splits < 2:
                    n_splits = min(2, len(y_train))

            if n_splits >= 2 and n_splits <= min_class_count:
                try:
                    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
                except ValueError:
                    cv = KFold(n_splits=min(n_splits, len(y_train)), shuffle=True, random_state=42)
            else:
                cv = KFold(n_splits=min(n_splits, len(y_train)), shuffle=True, random_state=42)
        else:
            cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)

        for name, model in models.items():
            try:
                scores = cross_val_score(
                    model,
                    X_train,
                    y_train,
                    cv=cv,
                    scoring=scoring
                )

                score = float(np.mean(scores))

                if score > best_score:
                    best_score = score
                    best_model = model
                    best_name = name

            except Exception:
                continue

        if best_model is None:
            raise RuntimeError("No valid model could be trained.")

        best_model.fit(X_train, y_train)

        self.model = best_model
        self.best_model_name = best_name
        self.best_score = best_score

        self.X_test = X_test
        self.y_test = y_test


    # -------------------------
    # CROSS-VALIDATE
    # -------------------------
    def cross_validate(self):
        if self.task == "classification":
            scoring = "accuracy"
        else:
            scoring = "r2"

        n_splits = min(5, len(self.y_train))
        if n_splits < 2:
            n_splits = 2

        if self.task == "classification":
            min_class_count = int(self.y_train.value_counts().min())
            if n_splits > min_class_count:
                n_splits = min(min_class_count, len(self.y_train))
                if n_splits < 2:
                    n_splits = min(2, len(self.y_train))

            if n_splits >= 2 and n_splits <= min_class_count:
                cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
            else:
                cv = KFold(n_splits=min(n_splits, len(self.y_train)), shuffle=True, random_state=42)
        else:
            cv = KFold(n_splits=n_splits, shuffle=True, random_state=42)

        scores = cross_val_score(
            self.model,
            self.X_train,
            self.y_train,
            cv=cv,
            scoring=scoring
        )

        self.cv_score = float(np.mean(scores))


    # -------------------------
    # EVALUATE
    # -------------------------
    def evaluate(self):

        if self.task == "clustering":
            return {
                "task": "clustering",
                "model": self.best_model_name,
                "inertia": self.best_score,
                "clusters": 3
            }

        preds = self.model.predict(self.X_test)

        if self.task == "classification":
            return {
                "accuracy": accuracy_score(self.y_test, preds)
            }

        return {
            "r2_score": r2_score(self.y_test, preds)
        }


    # -------------------------
    # BASELINE
    # -------------------------
    def baseline(self):
        if self.task == "classification":
            dummy = DummyClassifier(strategy="most_frequent")
        else:
            dummy = DummyRegressor(strategy="mean")

        dummy.fit(self.X_train, self.y_train)
        preds = dummy.predict(self.X_test)

        if self.task == "classification":
            score = accuracy_score(self.y_test, preds)
        else:
            score = r2_score(self.y_test, preds)

        return {
            "baseline_model": type(dummy).__name__,
            "baseline_score": float(score)
        }


    # -------------------------
    # AUTO ML REPORT
    # -------------------------
    def automl_report(self):

        report = {
            "task": self.task,
            "best_model": self.best_model_name,
            "score": self.best_score
        }

        if self.cv_score is not None:
            report["cv_score"] = self.cv_score

        return report
