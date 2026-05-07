import traceback


class ProjectException(Exception):
    def __init__(self, message: str, error: Exception | None = None):
        self.message = message
        self.traceback = traceback.format_exc() if error else None
        super().__init__(self.message)

    def __str__(self) -> str:
        if self.traceback:
            return f"{self.message}\n{self.traceback}"
        return self.message


class DataIngestionError(ProjectException):
    pass


class DataPreprocessingError(ProjectException):
    pass


class ModelTrainingError(ProjectException):
    pass


class ModelPredictionError(ProjectException):
    pass
