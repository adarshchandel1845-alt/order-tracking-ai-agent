"""Tools, mock order database, Gemini function schemas, and safe dispatcher for TicketPilot."""

from __future__ import annotations

import re
from typing import Any, Callable

from google.genai import types

# ---------------------------------------------------------------------------
# Classification constants (mandatory categories vs. secondary labels)
# ---------------------------------------------------------------------------

MANDATORY_CATEGORIES: tuple[str, ...] = ("billing", "shipping", "bug", "other")

ADDITIONAL_LABELS: tuple[str, ...] = (
    "refund_request",
    "duplicate_charge",
    "order_status",
    "damaged_item",
    "general_inquiry",
    "application_error",
)

PRIORITY_LEVELS: tuple[str, ...] = ("low", "medium", "high")

# ---------------------------------------------------------------------------
# Mock order database
#
# Preserves all Week 1 orders (A123-A127) with their exact original
# customer, status, and expected_delivery values, plus Week 2 metadata
# required for refund-eligibility rules and additional edge-case orders.
# ---------------------------------------------------------------------------

DEFAULT_RETURN_WINDOW_DAYS = 14

orders: dict[str, dict[str, Any]] = {
    "A123": {
        "customer": "Rahul",
        "status": "Shipped",
        "expected_delivery": "Tomorrow",
        "amount": 1499,
        "days_since_delivery": None,
        "return_window_days": DEFAULT_RETURN_WINDOW_DAYS,
        "payment_status": "Paid",
    },
    "A124": {
        "customer": "Aman",
        "status": "Processing",
        "expected_delivery": "Not available yet",
        "amount": 899,
        "days_since_delivery": None,
        "return_window_days": DEFAULT_RETURN_WINDOW_DAYS,
        "payment_status": "Paid",
    },
    "A125": {
        "customer": "Priya",
        "status": "Delivered",
        "expected_delivery": "Already delivered",
        "amount": 1299,
        "days_since_delivery": 4,
        "return_window_days": DEFAULT_RETURN_WINDOW_DAYS,
        "payment_status": "Paid",
    },
    "A126": {
        "customer": "Rohan",
        "status": "Out for delivery",
        "expected_delivery": "Today",
        "amount": 2199,
        "days_since_delivery": None,
        "return_window_days": DEFAULT_RETURN_WINDOW_DAYS,
        "payment_status": "Paid",
    },
    "A127": {
        "customer": "Neha",
        "status": "Cancelled",
        "expected_delivery": "Not applicable",
        "amount": 649,
        "days_since_delivery": None,
        "return_window_days": DEFAULT_RETURN_WINDOW_DAYS,
        "payment_status": "Refunded",
    },
    "A128": {
        "customer": "Kavya",
        "status": "Delivered",
        "expected_delivery": "Already delivered",
        "amount": 2499,
        "days_since_delivery": 22,
        "return_window_days": DEFAULT_RETURN_WINDOW_DAYS,
        "payment_status": "Paid",
    },
    "A129": {
        "customer": "Vikram",
        "status": "Delivered",
        "expected_delivery": "Already delivered",
        "amount": 1799,
        "days_since_delivery": 5,
        "return_window_days": DEFAULT_RETURN_WINDOW_DAYS,
        "payment_status": "Paid",
    },
    "A130": {
        "customer": "Ananya",
        "status": "Delivered",
        "expected_delivery": "Already delivered",
        "amount": 3499,
        "days_since_delivery": 18,
        "return_window_days": DEFAULT_RETURN_WINDOW_DAYS,
        "payment_status": "Paid",
    },
}

# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _normalize_order_id(order_id: str) -> str:
    """Trim whitespace and uppercase an order ID for consistent lookups."""
    return order_id.strip().upper()


def _match_keywords(text: str, keywords: tuple[str, ...]) -> list[str]:
    """Return keywords that match whole words or phrases in lowercased text."""
    matches: list[str] = []
    for kw in keywords:
        pattern = r"\b" + re.escape(kw) + r"\b"
        if re.search(pattern, text):
            matches.append(kw)
    return matches


# ---------------------------------------------------------------------------
# Keyword rules for classify_ticket_category()
# Order determines precedence when a ticket contains multiple signals.
# ---------------------------------------------------------------------------

_CLASSIFICATION_RULES: tuple[dict[str, Any], ...] = (
    {
        "category": "bug",
        "additional_label": "application_error",
        "keywords": (
            "crash",
            "crashes",
            "crashed",
            "crashing",
            "error 500",
            "500 error",
            "server error",
            "internal server error",
            "bug",
            "glitch",
            "freeze",
            "freezes",
            "frozen",
            "broken button",
            "not loading",
            "won't load",
            "fails to load",
            "failed to load",
            "page error",
            "checkout error",
            "app error",
            "application error",
            "exception",
            "website down",
            "blank screen",
        ),
        "suggested_action": (
            "Log the application error with reproduction details and escalate to engineering."
        ),
    },
    {
        "category": "shipping",
        "additional_label": "damaged_item",
        "keywords": (
            "damaged",
            "damage",
            "broken item",
            "cracked",
            "shattered",
            "scratched",
            "defective",
            "wrong item",
            "missing item",
            "torn package",
            "leaking",
            "dented",
            "smashed",
        ),
        "suggested_action": (
            "Look up the order, check refund/replacement eligibility, and request damage photos."
        ),
    },
    {
        "category": "billing",
        "additional_label": "duplicate_charge",
        "keywords": (
            "charged twice",
            "double charge",
            "double charged",
            "duplicate charge",
            "charged multiple times",
            "two pending amounts",
            "pending charge",
            "pending charges",
            "two pending charges",
        ),
        "suggested_action": (
            "Investigate pending payment authorisations and request transaction "
            "references from the customer before taking billing action."
        ),
    },
    {
        "category": "billing",
        "additional_label": "refund_request",
        "keywords": (
            "refund",
            "refunds",
            "money back",
            "billing",
            "invoice",
            "receipt",
            "overcharged",
            "unauthorized charge",
            "payment issue",
            "payment failed",
            "chargeback",
            "reimburse",
            "reimbursement",
            "wrong amount",
            "return my order",
            "want to return",
            "cancel my order",
            "cancel order",
            "cancellation",
        ),
        "suggested_action": (
            "Look up the order and verify refund eligibility before responding."
        ),
    },
    {
        "category": "shipping",
        "additional_label": "order_status",
        "keywords": (
            "where is my order",
            "order status",
            "tracking",
            "track my order",
            "expected delivery",
            "delivery date",
            "delivery update",
            "when will it arrive",
            "when will my order",
            "shipped",
            "out for delivery",
            "delayed",
            "delay",
            "late delivery",
            "not arrived",
            "hasn't arrived",
            "still waiting",
            "dispatch",
            "package",
            "shipment",
            "shipping",
        ),
        "suggested_action": (
            "Look up the order status and share the latest delivery estimate."
        ),
    },
)

_HIGH_PRIORITY_KEYWORDS: tuple[str, ...] = (
    "urgent",
    "asap",
    "immediately",
    "charged twice",
    "double charge",
    "double charged",
    "duplicate charge",
    "unauthorized charge",
    "overcharged",
    "crash",
    "crashes",
    "crashed",
    "crashing",
    "error 500",
    "500 error",
    "server error",
    "internal server error",
    "website down",
    "damaged",
    "cracked",
    "shattered",
    "defective",
    "wrong item",
    "missing item",
    "leaking",
    "overdue",
    "days late",
)

_MEDIUM_PRIORITY_KEYWORDS: tuple[str, ...] = (
    "refund",
    "money back",
    "return my order",
    "want to return",
    "cancel my order",
    "cancel order",
    "cancellation",
    "delayed",
    "delay",
    "late delivery",
    "not arrived",
    "hasn't arrived",
    "billing",
    "invoice",
    "payment issue",
    "payment failed",
    "where is my order",
    "order status",
    "delivery update",
)

_DAMAGE_REASON_KEYWORDS: tuple[str, ...] = (
    "damaged",
    "damage",
    "broken",
    "cracked",
    "shattered",
    "defective",
    "faulty",
    "wrong item",
    "missing item",
    "leaking",
    "torn",
    "dented",
)

# ---------------------------------------------------------------------------
# Tool 1: lookup_order_status (preserved Week 1 contract + normalization)
# ---------------------------------------------------------------------------


def lookup_order_status(order_id: str) -> dict[str, Any]:
    """Look up an order by ID and return its current status and metadata.

    Preserves the Week 1 return contract:
    - Found: {"found": True, "order_id": <ID>, ...order fields...}
    - Miss:  {"found": False, "order_id": <ID>, "message": "Order not found"}
    """
    if not isinstance(order_id, str) or not order_id.strip():
        return {
            "found": False,
            "order_id": "" if order_id is None else str(order_id),
            "message": "Invalid order ID provided",
        }

    normalized_id = _normalize_order_id(order_id)

    if normalized_id in orders:
        return {
            "found": True,
            "order_id": normalized_id,
            **orders[normalized_id],
        }

    return {
        "found": False,
        "order_id": normalized_id,
        "message": "Order not found",
    }


# ---------------------------------------------------------------------------
# Tool 2: classify_ticket_category
# ---------------------------------------------------------------------------


def _determine_priority(
    text: str, category: str, additional_label: str
) -> str:
    """Assign low, medium, or high priority based on urgency and issue type."""
    if (
        category == "bug"
        or additional_label == "damaged_item"
        or _match_keywords(text, _HIGH_PRIORITY_KEYWORDS)
    ):
        return "high"

    if (
        category in ("billing", "shipping")
        or _match_keywords(text, _MEDIUM_PRIORITY_KEYWORDS)
    ):
        return "medium"

    return "low"


def classify_ticket_category(
    ticket_text: str, subject: str = ""
) -> dict[str, Any]:
    """Classify a support ticket into a mandatory category plus metadata.

    Mandatory `category` is always exactly one of:
    - billing
    - shipping
    - bug
    - other

    Additional metadata is additive and does not replace `category`:
    - additional_label: refund_request | duplicate_charge | order_status |
                        damaged_item | general_inquiry | application_error
    - priority: low | medium | high
    - matched_keywords: list of matched trigger keywords
    - suggested_action: concise next step for the support agent
    """
    safe_subject = subject if isinstance(subject, str) else ""
    safe_text = ticket_text if isinstance(ticket_text, str) else ""
    combined_text = f"{safe_subject} {safe_text}".lower().strip()

    category = "other"
    additional_label = "general_inquiry"
    matched_keywords: list[str] = []
    suggested_action = (
        "Answer the customer's general inquiry clearly and offer further assistance."
    )

    for rule in _CLASSIFICATION_RULES:
        hits = _match_keywords(combined_text, rule["keywords"])
        if hits:
            category = rule["category"]
            additional_label = rule["additional_label"]
            matched_keywords = hits
            suggested_action = rule["suggested_action"]
            break

    priority = _determine_priority(combined_text, category, additional_label)

    return {
        "category": category,
        "additional_label": additional_label,
        "priority": priority,
        "matched_keywords": matched_keywords,
        "suggested_action": suggested_action,
    }


# ---------------------------------------------------------------------------
# Tool 3: check_refund_eligibility
# ---------------------------------------------------------------------------


def check_refund_eligibility(
    order_id: str, reason: str = ""
) -> dict[str, Any]:
    """Evaluate whether an order is eligible for a refund under mock business rules.

    Mock Business Rules:
    1. Order not found -> ineligible (`order_not_found`).
    2. Status `Cancelled` -> ineligible (`already_cancelled`); reports prior
       payment/refund status so the agent does not double-refund.
    3. Status `Processing` -> eligible (`eligible_for_cancellation_refund`);
       order has not shipped yet, so a full cancellation refund is allowed.
    4. Status `Shipped` or `Out for delivery` -> ineligible (`in_transit`);
       customer must wait for delivery before initiating a return/refund.
    5. Status `Delivered` + damaged/defective/wrong-item reason -> eligible
       exception review (`eligible_exception_review`), even outside the
       standard return window, pending photo/quality verification.
    6. Status `Delivered` within `return_window_days` (default 14 days) ->
       eligible (`eligible_within_window`).
    7. Status `Delivered` past `return_window_days` -> ineligible
       (`window_expired`).
    8. Any other status -> ineligible pending manual review
       (`manual_review_required`).
    """
    if not isinstance(order_id, str) or not order_id.strip():
        return {
            "found": False,
            "order_id": "" if order_id is None else str(order_id),
            "eligible": False,
            "status": "invalid_order_id",
            "refund_amount": 0,
            "policy_note": "A valid order ID is required to check refund eligibility.",
            "reason_reviewed": reason if isinstance(reason, str) else "",
        }

    normalized_id = _normalize_order_id(order_id)
    reason_text = reason.strip() if isinstance(reason, str) else ""
    reason_lower = reason_text.lower()

    if normalized_id not in orders:
        return {
            "found": False,
            "order_id": normalized_id,
            "eligible": False,
            "status": "order_not_found",
            "refund_amount": 0,
            "policy_note": (
                f"Order {normalized_id} was not found. Ask the customer to verify "
                "their order ID before issuing a refund."
            ),
            "reason_reviewed": reason_text,
        }

    order = orders[normalized_id]
    order_status = order["status"]
    amount = order.get("amount", 0)
    payment_status = order.get("payment_status", "Unknown")
    days_since_delivery = order.get("days_since_delivery")
    return_window = order.get("return_window_days", DEFAULT_RETURN_WINDOW_DAYS)

    # Rule 2: Already cancelled
    if order_status == "Cancelled":
        return {
            "found": True,
            "order_id": normalized_id,
            "eligible": False,
            "status": "already_cancelled",
            "refund_amount": 0,
            "policy_note": (
                f"Order {normalized_id} is already cancelled "
                f"(payment status: {payment_status}). No new refund is needed."
            ),
            "reason_reviewed": reason_text,
        }

    # Rule 3: Processing (not yet dispatched)
    if order_status == "Processing":
        return {
            "found": True,
            "order_id": normalized_id,
            "eligible": True,
            "status": "eligible_for_cancellation_refund",
            "refund_amount": amount,
            "policy_note": (
                f"Order {normalized_id} is still processing and has not shipped yet. "
                "It is eligible for immediate cancellation and a full refund."
            ),
            "reason_reviewed": reason_text,
        }

    # Rule 4: In transit
    if order_status in ("Shipped", "Out for delivery"):
        return {
            "found": True,
            "order_id": normalized_id,
            "eligible": False,
            "status": "in_transit",
            "refund_amount": 0,
            "policy_note": (
                f"Order {normalized_id} is currently '{order_status}'. "
                "Refunds cannot be processed while in transit; please request a "
                "return after delivery."
            ),
            "reason_reviewed": reason_text,
        }

    # Rules 5-7: Delivered
    if order_status == "Delivered":
        is_damaged_or_wrong = bool(
            _match_keywords(reason_lower, _DAMAGE_REASON_KEYWORDS)
        )

        # Rule 5: Damaged/defective/wrong-item exception override
        if is_damaged_or_wrong:
            window_note = (
                f" (delivered {days_since_delivery} days ago; standard window is "
                f"{return_window} days)"
                if days_since_delivery is not None
                else ""
            )
            return {
                "found": True,
                "order_id": normalized_id,
                "eligible": True,
                "status": "eligible_exception_review",
                "refund_amount": amount,
                "policy_note": (
                    f"Damaged/defective or wrong-item claims qualify for refund or "
                    f"replacement review{window_note}. Request photo verification."
                ),
                "reason_reviewed": reason_text,
            }

        # Rule 6: Within standard return window
        if days_since_delivery is not None and days_since_delivery <= return_window:
            return {
                "found": True,
                "order_id": normalized_id,
                "eligible": True,
                "status": "eligible_within_window",
                "refund_amount": amount,
                "policy_note": (
                    f"Delivered {days_since_delivery} days ago, which is within the "
                    f"{return_window}-day return window. Eligible for a full refund."
                ),
                "reason_reviewed": reason_text,
            }

        # Rule 7: Outside standard return window
        if days_since_delivery is not None and days_since_delivery > return_window:
            return {
                "found": True,
                "order_id": normalized_id,
                "eligible": False,
                "status": "window_expired",
                "refund_amount": 0,
                "policy_note": (
                    f"Delivered {days_since_delivery} days ago, which exceeds the "
                    f"{return_window}-day return window. Not eligible for a standard "
                    "refund."
                ),
                "reason_reviewed": reason_text,
            }

        # Delivered, but missing delivery-age metadata
        return {
            "found": True,
            "order_id": normalized_id,
            "eligible": False,
            "status": "manual_review_required",
            "refund_amount": 0,
            "policy_note": (
                f"Order {normalized_id} is delivered, but delivery date metadata is "
                "missing. Escalate for manual eligibility review."
            ),
            "reason_reviewed": reason_text,
        }

    # Rule 8: Fallback for unrecognized status
    return {
        "found": True,
        "order_id": normalized_id,
        "eligible": False,
        "status": "manual_review_required",
        "refund_amount": 0,
        "policy_note": (
            f"Order status '{order_status}' requires manual refund review."
        ),
        "reason_reviewed": reason_text,
    }


# ---------------------------------------------------------------------------
# Gemini function-calling schemas
# ---------------------------------------------------------------------------

lookup_order_tool: dict[str, Any] = {
    "name": "lookup_order_status",
    "description": (
        "Look up the current status, customer, expected delivery, and payment "
        "details of an order using its order ID."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "order_id": {
                "type": "STRING",
                "description": "The unique ID of the order, for example A123.",
            }
        },
        "required": ["order_id"],
    },
}

classify_ticket_tool: dict[str, Any] = {
    "name": "classify_ticket_category",
    "description": (
        "Classify a customer support ticket into one mandatory category "
        "(billing, shipping, bug, or other) and return secondary metadata "
        "(additional_label, priority, matched_keywords, suggested_action). "
        "Duplicate or multiple pending charges belong to billing with the "
        "duplicate_charge label. Use refund_request only for genuine refund, "
        "return, or cancellation requests. Do not recommend an order lookup "
        "when no order ID is available."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "ticket_text": {
                "type": "STRING",
                "description": "The body/message of the customer support ticket.",
            },
            "subject": {
                "type": "STRING",
                "description": "Optional subject line of the support ticket.",
            },
        },
        "required": ["ticket_text"],
    },
}

check_refund_tool: dict[str, Any] = {
    "name": "check_refund_eligibility",
    "description": (
        "Check whether an order is eligible for a refund or cancellation refund "
        "based on its current status, delivery age, return window, and reason."
    ),
    "parameters": {
        "type": "OBJECT",
        "properties": {
            "order_id": {
                "type": "STRING",
                "description": "The unique ID of the order to evaluate, e.g. A125.",
            },
            "reason": {
                "type": "STRING",
                "description": (
                    "Optional customer-stated reason for the refund request, "
                    "e.g. 'item arrived damaged' or 'changed mind'."
                ),
            },
        },
        "required": ["order_id"],
    },
}

ALL_TOOL_SCHEMAS: list[dict[str, Any]] = [
    lookup_order_tool,
    classify_ticket_tool,
    check_refund_tool,
]

ticket_pilot_tool = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(**schema) for schema in ALL_TOOL_SCHEMAS
    ]
)

# ---------------------------------------------------------------------------
# Safe tool registry & dispatcher
# ---------------------------------------------------------------------------

TOOL_REGISTRY: dict[str, Callable[..., dict[str, Any]]] = {
    "lookup_order_status": lookup_order_status,
    "classify_ticket_category": classify_ticket_category,
    "check_refund_eligibility": check_refund_eligibility,
}


def execute_tool(name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    """Safely dispatch a tool call by name and return a JSON-serializable dict.

    Never raises on unknown tools, invalid argument shapes, or runtime errors;
    instead returns a structured error dictionary so the agent loop can recover.
    """
    if name not in TOOL_REGISTRY:
        return {
            "error": True,
            "error_type": "unknown_tool",
            "tool": name,
            "message": f"Unknown tool '{name}'.",
            "available_tools": sorted(TOOL_REGISTRY.keys()),
        }

    if args is None:
        call_args: dict[str, Any] = {}
    elif isinstance(args, dict):
        call_args = args
    else:
        return {
            "error": True,
            "error_type": "invalid_arguments",
            "tool": name,
            "message": "Tool arguments must be provided as a dictionary.",
        }

    try:
        result = TOOL_REGISTRY[name](**call_args)
    except TypeError as exc:
        return {
            "error": True,
            "error_type": "invalid_arguments",
            "tool": name,
            "message": f"Invalid arguments for '{name}': {exc}",
        }
    except Exception as exc:
        return {
            "error": True,
            "error_type": "execution_error",
            "tool": name,
            "message": f"Tool '{name}' failed: {exc}",
        }

    if not isinstance(result, dict):
        return {
            "error": True,
            "error_type": "invalid_return_type",
            "tool": name,
            "message": f"Tool '{name}' returned non-dict result.",
        }

    return result
