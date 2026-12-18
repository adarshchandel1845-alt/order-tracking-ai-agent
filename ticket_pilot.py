"""TicketPilot — Week 2 Multi-Tool Customer Support Triage Agent.

Batch-processes customer support tickets from tickets.json using Google Gemini
function calling with the three tools, schemas, and safe dispatcher defined in
tools.py. Preserves main.py untouched as the Week 1 interactive script.
"""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

from tools import MANDATORY_CATEGORIES, execute_tool, ticket_pilot_tool

# ---------------------------------------------------------------------------
# Configuration (mirrors Week 1 Gemini setup without importing main.py)
# ---------------------------------------------------------------------------

MODEL = "gemini-3.8-flash"
MAX_ROUNDS = 5
TICKETS_FILE = Path(__file__).resolve().parent / "tickets.json"

SYSTEM_INSTRUCTION = """You are TicketPilot, a customer support triage agent.

Role:
- Analyze incoming customer support tickets, gather verified facts using the
  provided tools, classify each ticket, and draft a helpful customer reply.

Responsibilities:
1. Always call `classify_ticket_category` first using the ticket's message body
   and subject to determine its mandatory category (`billing`, `shipping`, `bug`,
   or `other`) and secondary metadata.
2. Whenever a ticket includes an `order_id` or mentions an order ID, call
   `lookup_order_status` to retrieve verified order details.
3. Whenever a ticket asks about a refund, return, cancellation, replacement, or
   damaged/defective item and has an order ID, call `check_refund_eligibility`
   with the order ID and the customer's stated reason.
4. Once you have gathered all necessary tool results, write a concise, polite,
   and empathetic reply directly addressing the customer's issue.

Boundaries:
- Never invent, guess, or assume order statuses, delivery dates, refund amounts,
  payment states, or refund eligibility. Base every factual claim strictly on
  tool outputs.
- Do not promise a refund, replacement, or timeline unless the tool output
  explicitly supports it.
- For bugs/application errors, acknowledge the issue, note that it is being
  escalated to engineering, and do not promise an immediate fix ETA.
- If information is missing (such as no order ID when one is needed), politely
  ask the customer to provide it.
- Do not call tools unnecessarily once you already have the facts needed to
  respond.
"""


# ---------------------------------------------------------------------------
# Setup helpers
# ---------------------------------------------------------------------------


def create_gemini_client() -> genai.Client:
    """Load .env and initialize the Gemini client using GEMINI_API_KEY."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Gemini API key not found. Check your .env file.")
    return genai.Client(api_key=api_key)


def build_config() -> types.GenerateContentConfig:
    """Build the GenerateContentConfig attached to every Gemini request."""
    return types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        tools=[ticket_pilot_tool],
    )


def load_tickets(path: Path = TICKETS_FILE) -> list[dict[str, Any]]:
    """Load and validate customer support tickets from tickets.json."""
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list) or not data:
        raise ValueError(f"{path.name} must contain a non-empty JSON list of tickets.")

    return data


def format_ticket_prompt(ticket: dict[str, Any]) -> str:
    """Format a single ticket dictionary into the initial user prompt."""
    order_id = ticket.get("order_id")
    order_line = order_id if order_id is not None else "None"
    return (
        "Please triage the following customer support ticket and draft a reply.\n\n"
        f"Ticket ID: {ticket.get('ticket_id', 'UNKNOWN')}\n"
        f"Customer Email: {ticket.get('customer_email', 'N/A')}\n"
        f"Order ID: {order_line}\n"
        f"Subject: {ticket.get('subject', '')}\n"
        f"Message:\n{ticket.get('body', '')}"
    )


def _get_error_text(exc: Exception) -> str:
    """Collect searchable lowercase text from an API exception."""
    parts = [str(exc)]
    for attr in ("status", "message", "details"):
        value = getattr(exc, attr, None)
        if value is not None:
            parts.append(str(value))
    return " ".join(parts).lower()


def _is_rate_limit_or_quota_error(exc: Exception) -> bool:
    """Return True if an exception represents an HTTP 429 or quota error."""
    code = getattr(exc, "code", None)
    status_code = getattr(exc, "status_code", None)
    status = str(getattr(exc, "status", "")).upper()

    if code == 429 or status_code == 429 or status == "RESOURCE_EXHAUSTED":
        return True

    text = _get_error_text(exc)
    markers = (
        "429",
        "resource_exhausted",
        "rate limit",
        "too many requests",
        "quota",
    )
    return any(marker in text for marker in markers)


def _is_daily_quota_exhausted(exc: Exception) -> bool:
    """Return True only when a 429/quota error indicates daily quota exhaustion."""
    if not _is_rate_limit_or_quota_error(exc):
        return False

    text = _get_error_text(exc)
    daily_markers = (
        "perday",
        "per day",
        "per-day",
        "daily quota",
        "daily limit",
        "requests per day",
        "tokens per day",
        "generaterequestsperday",
    )
    return any(marker in text for marker in daily_markers)


def _classify_api_exception(exc: Exception) -> str:
    """Map an API exception to its dedicated processing status."""
    if _is_daily_quota_exhausted(exc):
        return "quota_exhausted"
    if _is_rate_limit_or_quota_error(exc):
        return "rate_limited"
    return "api_error"


def _make_ticket_result(
    ticket: dict[str, Any],
    *,
    status: str,
    rounds_used: int = 0,
    category: str | None = None,
    additional_label: str = "N/A",
    priority: str = "N/A",
    matched_keywords: list[str] | None = None,
    suggested_action: str = "",
    tool_calls: list[dict[str, Any]] | None = None,
    drafted_reply: str | None = None,
    error_message: str | None = None,
) -> dict[str, Any]:
    """Build a standardized triage result dict with strict category validation."""
    safe_category = category if category in MANDATORY_CATEGORIES else None
    return {
        "ticket_id": str(ticket.get("ticket_id", "UNKNOWN")),
        "subject": ticket.get("subject", ""),
        "order_id": ticket.get("order_id"),
        "status": status,
        "rounds_used": rounds_used,
        "category": safe_category,
        "additional_label": additional_label,
        "priority": priority,
        "matched_keywords": list(matched_keywords) if matched_keywords else [],
        "suggested_action": suggested_action,
        "tool_calls": list(tool_calls) if tool_calls else [],
        "drafted_reply": drafted_reply,
        "error_message": error_message,
    }


def _safe_extract_text(response: Any) -> str:
    """Safely extract text from a Gemini response object."""
    text = getattr(response, "text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()
    return (
        "Thank you for contacting support. A specialist will review your "
        "ticket and follow up shortly."
    )


def _make_safe_cap_reply(ticket_id: str) -> str:
    """Return a non-fabricated fallback reply when MAX_ROUNDS is reached."""
    return (
        f"Thank you for reaching out regarding ticket {ticket_id}. "
        "Your request requires further review by a human support specialist "
        "before we can confirm any order or refund details. We will follow up "
        "shortly with verified information."
    )


# ---------------------------------------------------------------------------
# Multi-round tool-calling loop
# ---------------------------------------------------------------------------


def triage_ticket(
    ticket: dict[str, Any],
    client: Any,
    model: str = MODEL,
    max_rounds: int = MAX_ROUNDS,
) -> dict[str, Any]:
    """Run the multi-round Gemini tool-calling loop for a single ticket.

    - Keeps `system_instruction` and `tools` config attached on every request.
    - Preserves `response.candidates[0].content` verbatim when appending tool
      results back into conversation history.
    - Bundles all parallel tool responses from a turn into one user message.
    - Enforces a hard safety cap of `max_rounds` (default: 5).
    """
    ticket_id = str(ticket.get("ticket_id", "UNKNOWN"))
    config = build_config()

    contents: list[types.Content] = [
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=format_ticket_prompt(ticket))],
        )
    ]

    tool_calls_log: list[dict[str, Any]] = []
    category: str | None = None
    additional_label = "N/A"
    priority = "N/A"
    matched_keywords: list[str] = []
    suggested_action = ""

    for round_num in range(1, max_rounds + 1):
        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=config,
        )

        function_calls = getattr(response, "function_calls", None)

        # No more tool calls requested -> final drafted reply is ready.
        if not function_calls:
            return _make_ticket_result(
                ticket,
                status="completed",
                rounds_used=round_num,
                category=category,
                additional_label=additional_label,
                priority=priority,
                matched_keywords=matched_keywords,
                suggested_action=suggested_action,
                tool_calls=tool_calls_log,
                drafted_reply=_safe_extract_text(response),
                error_message=None,
            )

        # Preserve the model's function-call turn verbatim in conversation history.
        candidates = getattr(response, "candidates", None)
        if candidates:
            contents.append(candidates[0].content)

        # Execute all tool calls requested in this round and collect responses.
        function_response_parts: list[types.Part] = []

        for function_call in function_calls:
            tool_name = function_call.name
            raw_args = getattr(function_call, "args", None)
            tool_args = dict(raw_args) if raw_args is not None else {}

            result = execute_tool(tool_name, tool_args)

            tool_calls_log.append(
                {
                    "round": round_num,
                    "name": tool_name,
                    "args": tool_args,
                    "result": result,
                }
            )

            # Capture classification fields from classify_ticket_category output.
            if tool_name == "classify_ticket_category" and not result.get("error"):
                returned_category = result.get("category")
                if returned_category in MANDATORY_CATEGORIES:
                    category = returned_category
                else:
                    print(
                        f"[WARNING] Ticket {ticket_id}: unexpected category "
                        f"'{returned_category}', defaulting to 'other'."
                    )
                    category = "other"

                additional_label = str(result.get("additional_label", "N/A"))
                priority = str(result.get("priority", "N/A"))
                matched_keywords = list(result.get("matched_keywords", []))
                suggested_action = str(result.get("suggested_action", ""))

            function_response_parts.append(
                types.Part.from_function_response(
                    name=tool_name,
                    response=result,
                )
            )

        # Send all tool responses from this round back together in one user turn.
        contents.append(
            types.Content(
                role="user",
                parts=function_response_parts,
            )
        )

    # Hard safety cap reached: log warning and stop safely without fabricating facts.
    print(
        f"[WARNING] Ticket {ticket_id}: reached maximum of {max_rounds} "
        "tool-calling rounds. Stopping safely without inventing information."
    )

    return _make_ticket_result(
        ticket,
        status="max_rounds_reached",
        rounds_used=max_rounds,
        category=category,
        additional_label=additional_label,
        priority=priority,
        matched_keywords=matched_keywords,
        suggested_action=suggested_action,
        tool_calls=tool_calls_log,
        drafted_reply=_make_safe_cap_reply(ticket_id),
        error_message=None,
    )


# ---------------------------------------------------------------------------
# Console reporting & batch runner
# ---------------------------------------------------------------------------


def print_ticket_result(result: dict[str, Any], max_rounds: int = MAX_ROUNDS) -> None:
    """Print triage results, tool trace, error details, and drafted reply."""
    separator = "=" * 78
    category_display = (
        result["category"] if result["category"] is not None else "None (not classified)"
    )

    print(f"\n{separator}")
    print(
        f"Ticket ID: {result['ticket_id']} | "
        f"Status: {result['status']} | "
        f"Rounds: {result['rounds_used']}/{max_rounds}"
    )
    print(f"Suggested Category: {category_display}")
    print(f"Additional Label:   {result['additional_label']}")
    print(f"Priority:           {result['priority']}")
    if result.get("matched_keywords"):
        print(f"Matched Keywords:   {', '.join(result['matched_keywords'])}")
    if result.get("suggested_action"):
        print(f"Suggested Action:   {result['suggested_action']}")
    if result.get("error_message"):
        print(f"Error Details:      {result['error_message']}")

    print("\nTools Called:")
    tool_calls = result.get("tool_calls", [])
    if not tool_calls:
        print("  (none)")
    else:
        for idx, call in enumerate(tool_calls, start=1):
            print(f"  {idx}. [Round {call['round']}] {call['name']}")
            print(f"     Args:   {json.dumps(call['args'], ensure_ascii=False)}")
            print(f"     Result: {json.dumps(call['result'], ensure_ascii=False)}")

    print("\nDrafted Customer Reply:")
    drafted_reply = result.get("drafted_reply")
    if drafted_reply:
        print(drafted_reply)
    else:
        print(f"(unavailable — processing status: {result['status']})")
    print(separator)


def print_batch_summary(results: list[dict[str, Any]]) -> None:
    """Print summary counts keeping processing statuses separate from categories."""
    status_counts = Counter(r["status"] for r in results)
    category_counts = Counter(
        r["category"] for r in results if r["category"] in MANDATORY_CATEGORIES
    )
    unclassified_count = sum(
        1 for r in results if r["category"] not in MANDATORY_CATEGORIES
    )
    total_tool_calls = sum(len(r.get("tool_calls", [])) for r in results)
    api_failure_statuses = ("api_error", "rate_limited", "quota_exhausted")
    total_api_failures = sum(status_counts.get(s, 0) for s in api_failure_statuses)

    print("\n" + "#" * 78)
    print("BATCH SUMMARY")
    print("#" * 78)
    print(f"Total Tickets:            {len(results)}")
    print(f"Completed:                {status_counts.get('completed', 0)}")
    print(f"Max Rounds Reached:       {status_counts.get('max_rounds_reached', 0)}")
    print(f"API Failures (total):     {total_api_failures}")
    print(f"  - api_error:            {status_counts.get('api_error', 0)}")
    print(f"  - rate_limited:         {status_counts.get('rate_limited', 0)}")
    print(f"  - quota_exhausted:      {status_counts.get('quota_exhausted', 0)}")
    print(f"Skipped (daily quota):    {status_counts.get('skipped_quota_exhausted', 0)}")
    print(f"Unclassified (category):  {unclassified_count}")
    print(f"Total Tool Calls:         {total_tool_calls}")
    print(f"Categories:               {dict(sorted(category_counts.items()))}")
    print("#" * 78)


def run_batch(
    tickets: list[dict[str, Any]] | None = None,
    client: Any | None = None,
    model: str = MODEL,
    max_rounds: int = MAX_ROUNDS,
) -> list[dict[str, Any]]:
    """Process all tickets in batch with safe error and quota handling."""
    ticket_list = tickets if tickets is not None else load_tickets()
    gemini_client = client if client is not None else create_gemini_client()

    print(
        f"TicketPilot starting batch run: {len(ticket_list)} tickets "
        f"(model={model}, max_rounds={max_rounds})"
    )

    results: list[dict[str, Any]] = []
    daily_quota_exhausted = False

    for ticket in ticket_list:
        ticket_id = str(ticket.get("ticket_id", "UNKNOWN"))

        if daily_quota_exhausted:
            result = _make_ticket_result(
                ticket,
                status="skipped_quota_exhausted",
                category=None,
                drafted_reply=None,
                error_message="Skipped because the daily Gemini API quota was exhausted.",
            )
            results.append(result)
            print_ticket_result(result, max_rounds=max_rounds)
            continue

        try:
            result = triage_ticket(
                ticket=ticket,
                client=gemini_client,
                model=model,
                max_rounds=max_rounds,
            )
        except Exception as exc:
            failure_status = _classify_api_exception(exc)

            if failure_status == "quota_exhausted":
                daily_quota_exhausted = True
                print(
                    f"[WARNING] Ticket {ticket_id}: daily Gemini quota exhausted. "
                    "Stopping further API calls and marking remaining tickets skipped."
                )
            elif failure_status == "rate_limited":
                print(
                    f"[WARNING] Ticket {ticket_id}: temporary 429 rate limit hit; "
                    f"continuing batch. Details: {exc}"
                )
            else:
                print(f"[ERROR] Ticket {ticket_id} failed ({failure_status}): {exc}")

            result = _make_ticket_result(
                ticket,
                status=failure_status,
                category=None,
                drafted_reply=None,
                error_message=str(exc),
            )

        results.append(result)
        print_ticket_result(result, max_rounds=max_rounds)

    print_batch_summary(results)
    return results


def main() -> None:
    """CLI entry point for the Week 2 TicketPilot batch run."""
    run_batch()


if __name__ == "__main__":
    main()
