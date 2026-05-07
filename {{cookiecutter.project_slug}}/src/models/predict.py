from pathlib import Path

import numpy as np
import pandas as pd

from src.config.config import config
from src.utils.exception import ModelPredictionError
from src.utils.logger import get_logger
from src.utils.utils import load_object

logger = get_logger(__name__)

MODEL_PATH = Path(config["paths"]["model_dir"]) / "model.joblib"


class Predictor:
    def __init__(self):
        self.model = load_object(MODEL_PATH)

    def predict(self, data: pd.DataFrame | np.ndarray) -> np.ndarray:
        try:
            predictions = self.model.predict(data)
            logger.info(f"Predicted {len(predictions)} samples")
            return predictions
        except Exception as e:
            raise ModelPredictionError("Prediction failed", e) from e

    def predict_proba(self, data: pd.DataFrame | np.ndarray) -> np.ndarray:
        try:
            return self.model.predict_proba(data)
        except Exception as e:
            raise ModelPredictionError(
                "Probability prediction failed", e
                ) from e
