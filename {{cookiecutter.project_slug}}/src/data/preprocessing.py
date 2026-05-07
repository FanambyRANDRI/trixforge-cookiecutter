from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config.config import config
from src.utils.exception import DataPreprocessingError
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DataPreprocessor:
    def __init__(self):
        self.processed_dir = Path(config["paths"]["processed_dir"])
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.test_size = config["model"]["test_size"]
        self.random_state = config["model"]["random_state"]

    def preprocess(
            self, df: pd.DataFrame
            ) -> tuple[pd.DataFrame, pd.DataFrame]:
        try:
            logger.info("Starting preprocessing")
            df = self._clean(df)
            train_df, test_df = train_test_split(
                df, test_size=self.test_size, random_state=self.random_state
            )
            train_df.to_csv(self.processed_dir / "train.csv", index=False)
            test_df.to_csv(self.processed_dir / "test.csv", index=False)
            logger.info(f"Train: {train_df.shape}, Test: {test_df.shape}")
            return train_df, test_df
        except Exception as e:
            raise DataPreprocessingError("Preprocessing failed", e) from e

    def _clean(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.drop_duplicates()
        df = df.dropna()
        return df


if __name__ == "__main__":
    preprocessor = DataPreprocessor()
