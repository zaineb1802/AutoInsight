"""Errors whose message is meant to be shown to the user as-is."""


class InputValidationError(ValueError):
    """The dataset or the request cannot be processed. Never retried."""
