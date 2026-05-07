import logging
import pandas as pd
from src.config.config import config

from src.utils.logger import get_logger
from src.utils.exception import (
        DataIngestionError,
        DataPreprocessingError,
        ModelPredictionError,
        ModelTrainingError,
        ProjectException,
    )
from src.utils.helpers import (
    ensure_dir,
    read_csv_safe,
    save_csv
)
from src.utils.utils import (
    load_object, save_object
)


def test_config_loads():

    assert "paths" in config
    assert "model" in config


def test_logger_returns_logger():

    logger = get_logger("test")
    assert isinstance(logger, logging.Logger)


def test_exception_classes():

    for cls in [
        DataIngestionError, DataPreprocessingError,
        ModelTrainingError, ModelPredictionError
    ]:
        assert issubclass(cls, ProjectException)


def test_helpers_ensure_dir(tmp_path):

    new_dir = tmp_path / "sub" / "dir"
    result = ensure_dir(new_dir)
    assert result.exists()


def test_helpers_save_read_csv(tmp_path):

    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    path = tmp_path / "test.csv"
    save_csv(df, path)
    loaded = read_csv_safe(path)
    assert list(loaded.columns) == ["a", "b"]
    assert len(loaded) == 2


def test_utils_save_load_object(tmp_path):

    obj = {"key": "value"}
    path = tmp_path / "obj.joblib"
    save_object(obj, path)
    loaded = load_object(path)
    assert loaded == obj
