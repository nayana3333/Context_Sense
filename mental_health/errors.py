"""Typed API errors."""


class ApiError(Exception):
    status_code = 400
    code = "bad_request"

    def __init__(self, message: str, *, code: str | None = None, field: str | None = None):
        super().__init__(message)
        self.message = message
        self.code = code or self.code
        self.field = field

    def to_dict(self) -> dict:
        details = {"code": self.code, "message": self.message}
        if self.field:
            details["field"] = self.field
        return {"error": details}


class ValidationError(ApiError):
    status_code = 422
    code = "validation_error"


class ModelUnavailableError(ApiError):
    status_code = 503
    code = "model_unavailable"


class UnknownModelError(ApiError):
    status_code = 404
    code = "unknown_model"
