"""Exceptions shared by the chain backends."""

from __future__ import annotations


class ChainError(Exception):
    """Base class for everything the chain layer raises on purpose."""


class ChainConnectionError(ChainError):
    """The node could not be reached, or answered nonsense."""


class ChainRevert(ChainError):
    """A call or transaction reverted.

    ``error`` is the Solidity custom error name (``"NotCoordinator"``, ``"NotFinalizable"``, ...),
    or ``"Error"`` for a plain ``require`` string, ``"Panic"`` for an arithmetic/assert panic and
    ``"Unknown"`` when the revert data could not be decoded. ``args_`` are the decoded arguments.
    The in-memory chain raises the same names the contracts do.
    """

    def __init__(
        self, error: str, args_: tuple = (), *, tx_hash: str | None = None, detail: str = ""
    ) -> None:
        self.error = error
        self.args_ = tuple(args_)
        self.tx_hash = tx_hash
        self.detail = detail
        shown = f"{error}({', '.join(map(str, self.args_))})" if self.args_ else error
        super().__init__(f"reverted: {shown}" + (f" [{detail}]" if detail else ""))


class TransactionFailed(ChainError):
    """A transaction was mined but its receipt says it failed, or it was never mined in time."""

    def __init__(self, message: str, tx_hash: str | None = None) -> None:
        self.tx_hash = tx_hash
        super().__init__(message)


class NotConfigured(ChainError):
    """The operation needs something (a private key, a contract address) that was not provided."""
