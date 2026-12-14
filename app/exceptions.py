"""Application errors with separate internal and client-safe messages."""

DEFAULT_USER_MESSAGE = "The service is temporarily unavailable; please try again."


class AppBaseError(Exception):
    """Base error for failures that can cross an application boundary."""

    def __init__(
        self,
        detail: str,
        user_message: str = DEFAULT_USER_MESSAGE,
        code: str = "INTERNAL_ERROR",
    ):
        super().__init__(detail)
        self.detail = detail
        self.user_message = user_message
        self.code = code

    def __str__(self) -> str:
        return self.user_message


class AuthenticationError(AppBaseError):
    def __init__(
        self,
        detail: str,
        user_message: str,
        code: str = "AUTH_ERROR",
    ):
        super().__init__(detail, user_message, code)


class IngestionError(AppBaseError):
    def __init__(
        self,
        detail: str,
        user_message: str = "Document ingestion failed.",
        code: str = "INGESTION_ERROR",
    ):
        super().__init__(detail, user_message, code)


class RetrievalError(AppBaseError):
    def __init__(self, detail: str, code: str = "RETRIEVAL_ERROR"):
        super().__init__(detail, code=code)


class LLMServiceError(AppBaseError):
    def __init__(self, detail: str, code: str = "LLM_ERROR"):
        super().__init__(detail, code=code)
