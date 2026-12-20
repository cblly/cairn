"""Reward arithmetic, integer wei only."""

from __future__ import annotations

from fractions import Fraction


def slot_value(pool: int, participants: int) -> int:
    """Value of one participant slot in a round: ``pool // participants``."""
    if participants <= 0:
        return 0
    return pool // participants


def allocate(pool: int, participants: int, paid: list[str]) -> dict[str, int]:
    """Each accepted survivor gets one slot; the remainder stays in escrow for the sponsor.

    Never allocates more than ``pool``: ``len(set(paid)) <= participants`` is enforced.
    """
    unique = list(dict.fromkeys(paid))
    if len(unique) > participants:
        raise ValueError("more paid nodes than participants")
    slot = slot_value(pool, participants)
    return {a: slot for a in unique} if slot else {}


def cheating_unprofitable(audit_rate: float, slash: int, reward: int) -> bool:
    """audit_rate * slash > (1 - audit_rate) * reward, exactly (no float rounding)."""
    p = Fraction(audit_rate)
    return p * slash > (1 - p) * reward
