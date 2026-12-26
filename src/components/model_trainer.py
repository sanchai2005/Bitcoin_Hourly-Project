import os
import sys
import json
import numpy as np
import pandas as pd
from dataclasses import dataclass
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, brier_score_loss
from xgboost import XGBClassifier
from catboost import CatBoostClassifier

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object


@dataclass
class ModelTrainerConfig:
    """
    Configuration for trained model and evaluation report output paths.
    """
    trained_model_file_path: str = os.path.join("artifacts", "model.pkl")
    model_report_file_path: str = os.path.join("artifacts", "model_evaluation_report.json")


class ModelTrainer:
    """
    Train and evaluate classification models using TimeSeriesSplit CV:
    1. Run 5-fold walk-forward validation without shuffling
    2. Benchmark LogisticRegression, RandomForest, XGBoost, and CatBoost
    3. Measure Accuracy, Precision, F1-Score, and Brier Score (calibration)
    4. Evaluate the winning model on the holdout test set and save artifacts
    """
    def __init__(self):
        self.trainer_config = ModelTrainerConfig()

    def evaluate_models_with_timeseries_split(self, X_train: pd.DataFrame, y_train: pd.Series, models: dict, n_splits: int = 5) -> dict:
        """
        Evaluate models using TimeSeriesSplit (expanding window walk-forward CV).
        """
        try:
            logging.info(f"Starting TimeSeriesSplit Cross-Validation with {n_splits} folds...")
            tscv = TimeSeriesSplit(n_splits=n_splits)
            model_report = {}

            for model_name, model in models.items():
                logging.info(f"Evaluating model: {model_name}")
                fold_accuracies = []
                fold_precisions = []
                fold_f1s = []
                fold_briers = []

                for fold, (train_idx, val_idx) in enumerate(tscv.split(X_train)):
                    X_tr, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
                    y_tr, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]

                    model.fit(X_tr, y_tr)

                    y_pred = model.predict(X_val)
                    y_prob = model.predict_proba(X_val)[:, 1] if hasattr(model, "predict_proba") else y_pred

                    acc = accuracy_score(y_val, y_pred)
                    prec = precision_score(y_val, y_pred, zero_division=0)
                    f1 = f1_score(y_val, y_pred, zero_division=0)
                    brier = brier_score_loss(y_val, y_prob)

                    fold_accuracies.append(acc)
                    fold_precisions.append(prec)
                    fold_f1s.append(f1)
                    fold_briers.append(brier)

                mean_acc = float(np.mean(fold_accuracies))
                mean_prec = float(np.mean(fold_precisions))
                mean_f1 = float(np.mean(fold_f1s))
                mean_brier = float(np.mean(fold_briers))

                model_report[model_name] = {
                    "mean_accuracy": round(mean_acc, 4),
                    "mean_precision": round(mean_prec, 4),
                    "mean_f1": round(mean_f1, 4),
                    "mean_brier_score": round(mean_brier, 4),
                    "fold_accuracies": [round(float(a), 4) for a in fold_accuracies],
                }

                logging.info(
                    f"{model_name} -> Mean CV Accuracy: {mean_acc:.4f}, Mean Precision: {mean_prec:.4f}, "
                    f"Mean F1: {mean_f1:.4f}, Mean Brier: {mean_brier:.4f}"
                )

            return model_report

        except Exception as e:
            logging.error(f"Error in TimeSeriesSplit evaluation: {str(e)}")
            raise CustomException(e, sys)

    def initiate_model_trainer(self, train_path: str, test_path: str) -> dict:
        """
        Run the full model training workflow:
        1. Load processed train and test datasets
        2. Drop raw price-level columns to keep 21 stationary features
        3. Evaluate all models with TimeSeriesSplit CV
        4. Select the winner by highest Mean Accuracy (lowest Brier Score on ties)
        5. Retrain on full X_train, evaluate on holdout X_test, and save artifacts
        """
        try:
            logging.info(f"Loading processed datasets from {train_path} and {test_path}")
            train_df = pd.read_csv(train_path)
            test_df = pd.read_csv(test_path)

            # Drop timestamps, target columns, and correlated raw price levels
            drop_cols = [
                "open_time", "close_time", "next_close", "target",
                "open", "high", "low", "close",
                "ema_9", "ema_21", "ema_50",
                "bb_upper", "bb_lower",
            ]

            X_train = train_df.drop(columns=[col for col in drop_cols if col in train_df.columns])
            y_train = train_df["target"]

            X_test = test_df.drop(columns=[col for col in drop_cols if col in test_df.columns])
            y_test = test_df["target"]

            logging.info(f"Features used ({len(X_train.columns)} features): {list(X_train.columns)}")

            # Wrap StandardScaler inside Pipeline to prevent fold data leakage
            models = {
                "LogisticRegression": Pipeline([
                    ("scaler", StandardScaler()),
                    ("clf", LogisticRegression(max_iter=1000, C=0.1, random_state=42)),
                ]),
                "RandomForest": RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42),
                "XGBoost": XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42, eval_metric="logloss"),
                "CatBoost": CatBoostClassifier(iterations=100, depth=4, learning_rate=0.05, verbose=0, random_seed=42),
            }

            # Step 1: Benchmark models with TimeSeriesSplit CV
            cv_reports = self.evaluate_models_with_timeseries_split(X_train, y_train, models, n_splits=5)

            # Select winner by highest accuracy, breaking ties with lowest Brier score
            best_model_name = max(
                cv_reports,
                key=lambda k: (cv_reports[k]["mean_accuracy"], -cv_reports[k]["mean_brier_score"]),
            )
            best_model_score = cv_reports[best_model_name]["mean_accuracy"]
            best_model = models[best_model_name]

            logging.info(f"Best Model selected: {best_model_name} with CV Accuracy: {best_model_score:.4f}")

            # Step 2: Retrain winning model on the full training set
            best_model.fit(X_train, y_train)

            # Step 3: Evaluate on the unseen holdout test set
            test_preds = best_model.predict(X_test)
            test_probs = best_model.predict_proba(X_test)[:, 1] if hasattr(best_model, "predict_proba") else test_preds
            test_acc = accuracy_score(y_test, test_preds)
            test_prec = precision_score(y_test, test_preds, zero_division=0)
            test_f1 = f1_score(y_test, test_preds, zero_division=0)
            test_brier = brier_score_loss(y_test, test_probs)

            final_evaluation = {
                "best_model_name": best_model_name,
                "cv_results": cv_reports,
                "test_set_results": {
                    "accuracy": round(float(test_acc), 4),
                    "precision": round(float(test_prec), 4),
                    "f1_score": round(float(test_f1), 4),
                    "brier_score": round(float(test_brier), 4),
                },
                "feature_names": list(X_train.columns),
            }

            logging.info(f"Final Test Set Evaluation for {best_model_name}: {final_evaluation['test_set_results']}")

            # Step 4: Save evaluation report JSON
            os.makedirs(os.path.dirname(self.trainer_config.model_report_file_path), exist_ok=True)
            with open(self.trainer_config.model_report_file_path, "w", encoding="utf-8") as f:
                json.dump(final_evaluation, f, indent=4)

            # Step 5: Save winning model artifact
            save_object(
                file_path=self.trainer_config.trained_model_file_path,
                obj=best_model,
            )

            logging.info(f"Best model saved successfully at {self.trainer_config.trained_model_file_path}")
            return final_evaluation

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    print("Model Trainer module with TimeSeriesSplit is ready.")
