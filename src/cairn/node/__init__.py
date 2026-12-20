"""Cairn node: signed client, encrypted keystore, and the training agent.

Heavy imports (torch) are deferred until an attribute is first used.
"""

from __future__ import annotations

from importlib import import_module

_EXPORTS = {
    "DPLimits": "cairn.node.agent", "NodeAgent": "cairn.node.agent", "NodeLimits": "cairn.node.agent",
    "limit_threads": "cairn.node.agent", "CoordinatorClient": "cairn.node.client",
    "CairnError": "cairn.node.errors", "CoordinatorError": "cairn.node.errors",
    "FatalNodeError": "cairn.node.errors", "SecurityViolation": "cairn.node.errors",
}
__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    if name in _EXPORTS:
        return getattr(import_module(_EXPORTS[name]), name)
    raise AttributeError(name)
