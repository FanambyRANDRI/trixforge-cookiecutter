import numpy as np
import pandas as pd

from src.models.predict import Predictor
from src.utils.logger import get_logger

logger = get_logger(__name__)


def run_inference_pipeline(data: pd.DataFrame | np.ndarray) -> np.ndarray:
    logger.info("=== Inference Pipeline Start ===")
    predictor = Predictor()
    predictions = predictor.predict(data)
    logger.info("=== Inference Pipeline Complete ===")
    return predictions


if __name__ == "__main__":
    logger.info("Provide data to run_inference_pipeline(data)")
