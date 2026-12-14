"""Domain errors. The API layer maps each one to an HTTP status and the {success, data, message} envelope."""


class NudgeError(Exception):
    status_code = 400


class NotFoundError(NudgeError):
    status_code = 404


class StateError(NudgeError):
    """The request is valid but the dataset is not in the right state (e.g. mapping not confirmed yet)."""
    status_code = 409


class MappingError(NudgeError):
    status_code = 422


class InsufficientDataError(NudgeError):
    """The data cannot support the requested analysis. The message must say why."""
    status_code = 422
