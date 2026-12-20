"""Proof of delivery, so that a coordinator cannot claim a node was offline when it was not.

The coordinator signs a receipt for every upload that matters for pay. A node stops working for a
coordinator that does not return a valid one. If the published round later says the node did not
deliver, the receipts contradict the coordinator's own history: anyone can see that, witnesses
refuse payouts that ignore it, and the node is paid.

What cannot be proven: that an upload was sent but never accepted. From outside, a server refusing
an upload looks the same as a node that never sent it. But the node learns of it at once, before
doing any more work.
"""

from __future__ import annotations

from eth_account import Account
from eth_account.messages import encode_defunct

from cairn.protocol import Complaint, JobMode, JobSpec, Receipt, RoundView


def receipt_text(coordinator: str, round_id: str, node: str, kind: str, digest: str) -> str:
    return f"cairn-receipt-v1|{coordinator.lower()}|{round_id}|{node.lower()}|{kind}|{digest}"


def valid_receipt(coordinator: str, round_id: str, node: str, r: Receipt) -> bool:
    try:
        text = encode_defunct(text=receipt_text(coordinator, round_id, node, r.kind, r.digest))
        return Account.recover_message(text, signature=r.signature).lower() == coordinator.lower()
    except Exception:
        return False


def why_not_owed(spec: JobSpec, r: RoundView, c: Complaint, coordinator: str) -> str:
    """Empty if the complaint proves that the node delivered and was not credited, else the reason."""
    if c.round_id != r.id:
        return "the complaint is about another round"
    group = next((g for g in r.groups if c.node in g.members), None)
    if group is None:
        return "this node was not assigned work in that round"
    if group.donated:
        return "this node gives its work for free"
    if c.node in group.survivors:
        return "this node was credited with its work"
    if any(not valid_receipt(coordinator, r.id, c.node, x) for x in c.receipts):
        return "a receipt was not signed by the coordinator"
    have = {x.kind for x in c.receipts}
    if spec.mode is JobMode.COMPUTE:
        if group.fault != "dropout":
            return "the work was judged, not reported missing"
        return "" if "compute" in have else "no receipt for the update"
    if "masked" not in have:
        return "no receipt for the masked update"
    # a group that failed while unmasking needs that last step from each member too
    if not group.accepted and group.reason.startswith("unmask") and "unmask" not in have:
        return "no receipt for the unmasking step"
    return ""
