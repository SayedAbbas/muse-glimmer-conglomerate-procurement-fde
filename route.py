"""Deterministic handoff for model-normalized exceptions (no payment action)."""

from __future__ import annotations

from score import valid

QUEUE = {
    "po_invoice_amount_mismatch": "procurement_reconciliation",
    "duplicate_invoice": "accounts_payable_review",
    "missing_gstin": "tax_compliance_review",
    "unbudgeted_capex": "capex_controller_review",
}


def route(record: dict, *, authorized_entity: str) -> dict:
    if not valid(record):
        raise ValueError("Invalid normalization schema")
    if record["entity"] != authorized_entity:
        raise PermissionError("Entity mismatch: stop before queue insertion")
    return {"entity": authorized_entity, "review_queue": QUEUE[record["exception_type"]],
            "record_status": "pending_human_review", "payment_status": "unchanged",
            "source_ids": {"invoice_id": record["invoice_id"], "po_id": record["po_id"]}}
