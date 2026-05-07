from pathlib import Path

import mlflow
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.config.config import config
from src.utils.exception import ModelTrainingError
from src.utils.logger import get_logger
from src.utils.utils import save_object

logger = get_logger(__name__)

MODEL_PATH = Path(config["paths"]["model_dir"]) / "model.joblib"


class ModelTrainer:
    def __init__(self):
        self.random_state = config["model"]["random_state"]
        self.model = RandomForestClassifier(random_state=self.random_state)

    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> None:
        try:
            mlflow.set_tracking_uri(config["mlflow"]["tracking_uri"])
            mlflow.set_experiment(config["mlflow"]["experiment_name"])

            with mlflow.start_run():
                logger.info("Training model")
                self.model.fit(X_train, y_train)

                mlflow.sklearn.log_model(self.model, "model")
                mlflow.log_params(self.model.get_params())
                logger.info("Model logged to MLflow")

            save_object(self.model, MODEL_PATH)
            logger.info(f"Model saved to {MODEL_PATH}")
        except Exception as e:
            raise ModelTrainingError("Model training failed", e) from e


if __name__ == "__main__":
    trainer = ModelTrainer()
    logger.info(
        "Run the full training pipeline "
        "via src/pipelines/training_pipeline.py"
        )
