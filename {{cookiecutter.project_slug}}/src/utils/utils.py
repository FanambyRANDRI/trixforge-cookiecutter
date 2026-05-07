import time
import joblib
from pathlib import Path
from functools import wraps
from typing import Any

from src.utils.logger import get_logger

logger = get_logger(__name__)


def timer(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.info(f"{func.__name__} completed in {elapsed:.2f}s")
        return result
    return wrapper


def save_object(obj: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)
    logger.info(f"Object saved to {path}")


def load_object(path: str | Path) -> Any:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"No file found at {path}")
    obj = joblib.load(path)
    logger.info(f"Object loaded from {path}")
    return obj
