from src.data.ingestion import DataIngestion
from src.data.preprocessing import DataPreprocessor
from src.models.evaluate import ModelEvaluator
from src.models.train import ModelTrainer
from src.utils.logger import get_logger

logger = get_logger(__name__)


def run_training_pipeline(source: str) -> dict:
    logger.info("=== Training Pipeline Start ===")

    ingestion = DataIngestion()
    df = ingestion.ingest(source)

    preprocessor = DataPreprocessor()
    train_df, test_df = preprocessor.preprocess(df)

    # TODO: replace "target" with your actual target column name
    target_col = "target"
    X_train = train_df.drop(columns=[target_col])
    y_train = train_df[target_col]
    X_test = test_df.drop(columns=[target_col])
    y_test = test_df[target_col]

    trainer = ModelTrainer()
    trainer.train(X_train, y_train)

    evaluator = ModelEvaluator()
    metrics = evaluator.evaluate(trainer.model, X_test, y_test)

    logger.info("=== Training Pipeline Complete ===")
    return metrics


if __name__ == "__main__":
    import sys
    source = sys.argv[1] if len(sys.argv) > 1 else "data/raw/data.csv"
    run_training_pipeline(source)
