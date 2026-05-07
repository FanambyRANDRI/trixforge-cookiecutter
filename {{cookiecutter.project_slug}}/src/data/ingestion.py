from pathlib import Path

import pandas as pd

from src.config.config import config
from src.utils.exception import DataIngestionError
from src.utils.logger import get_logger

logger = get_logger(__name__)


class DataIngestion:
    def __init__(self):
        self.raw_dir = Path(config["paths"]["raw_dir"])
        self.raw_dir.mkdir(parents=True, exist_ok=True)

    def ingest(self, source: str | Path) -> pd.DataFrame:
        try:
            source = Path(source)
            logger.info(f"Ingesting data from {source}")
            df = pd.read_csv(source)
            output_path = self.raw_dir / source.name
            df.to_csv(output_path, index=False)
            logger.info(f"Raw data saved to {output_path} — shape: {df.shape}")
            return df
        except Exception as e:
            raise DataIngestionError("Data ingestion failed", e) from e


if __name__ == "__main__":
    ingestion = DataIngestion()
    # ingestion.ingest("path/to/your/data.csv")
