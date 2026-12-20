"""Donated compute: help train a job without a wallet, tokens, stake or pay.

A donor signs a pledge once. It marks the address as a donor for good, and it is what lets witnesses
tell a real donor from a paid node that a dishonest coordinator relabels to avoid paying it.

Donors have nothing at stake, so their work is checked instead, as BOINC does with adaptive
replication: always at first, then less often the longer a donor's record is clean, never below the
job's own audit rate. One clear fake and the address is turned away. New addresses are free, but
start again at being checked every time, and there is nothing to gain.

Donors only take part in compute jobs whose sponsor allows it. They are kept out of private jobs,
where free identities could be used to fill a secure aggregation group around one victim.
"""

from __future__ import annotations

from eth_account import Account
from eth_account.messages import encode_defunct

ALWAYS_CHECKED = 5  # clean results before checks begin to thin out


def pledge_text(coordinator: str, address: str) -> str:
    return (
        f"cairn-donor-v1|{coordinator.lower()}|{address.lower()}|"
        "I give this computer's work for free and will not be paid for it."
    )


def valid_pledge(coordinator: str, address: str, signature: str) -> bool:
    try:
        text = encode_defunct(text=pledge_text(coordinator, address))
        return Account.recover_message(text, signature=signature).lower() == address.lower()
    except Exception:
        return False


def check_rate(clean_results: int, job_audit_rate: float) -> float:
    """Chance that a donor's next result is replayed, after this many clean ones in a row."""
    return max(job_audit_rate, 1.0 / (1 + clean_results // ALWAYS_CHECKED))
