import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)

from src.utils.logger import get_logger

logger = get_logger(__name__)


class ModelEvaluator:
    def evaluate(
        self, model: BaseEstimator, X_test: pd.DataFrame, y_test: pd.Series
    ) -> dict:
        y_pred = model.predict(X_test)
        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(
                y_test, y_pred,
                average="weighted",
                zero_division=0
                ),
            "recall": recall_score(
                y_test, y_pred,
                average="weighted",
                zero_division=0
                ),
            "f1": f1_score(
                y_test, y_pred,
                average="weighted",
                zero_division=0
                ),
        }
        logger.info(f"Evaluation metrics: {metrics}")
        logger.info(
            "\n" + classification_report(
                y_test, y_pred, zero_division=0
                )
            )
        return metrics
