"""Exceptions raised by the node."""

from __future__ import annotations


class CairnError(Exception):
    """Base class; the CLI prints these as one-line messages, not tracebacks."""


class CoordinatorError(CairnError):
    """The coordinator answered with an HTTP error."""

    def __init__(self, status: int, detail: str):
        super().__init__(f"coordinator returned {status}: {detail}")
        self.status = status
        self.detail = detail


class SecurityViolation(CairnError):
    """The coordinator (or a peer) did something an honest one would not. The node refuses."""


class FatalNodeError(CairnError):
    """Retrying will not help (for example: no stake, wrong dataset shape)."""


class NoReceipt(SecurityViolation):
    """The coordinator took work without confirming it: stop before doing more."""
