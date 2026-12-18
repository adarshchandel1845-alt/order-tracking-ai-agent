# TicketPilot — AI Order Tracking & Support Triage Agent

A Python project built with Google's Gemini API (`google-genai` SDK) across two weeks of the SkillMe AI Engineer internship:

- **Week 1 — Order Tracking AI Agent (`main.py`):** Single-turn interactive CLI demonstrating Gemini function calling against a mock order database. Preserved unchanged.
- **Week 2 — TicketPilot (`ticket_pilot.py`):** Multi-tool customer support triage agent that batch-processes 14 fictional support tickets from `tickets.json` using a multi-round tool-calling loop with a 5-round safety cap, structured error handling, and offline regression tests.

## Project Structure

```text
skill me week 1/
│
├── main.py              # Week 1: Preserved interactive order tracking script
├── tools.py             # Week 2: Mock orders DB, 3 tools, schemas & safe dispatcher
├── tickets.json         # Week 2: 14 fictional customer support tickets
├── ticket_pilot.py      # Week 2: Multi-round triage agent & batch runner
├── test_regressions.py  # Week 2: Offline regression tests (no API calls)
├── .env                 # Local Gemini API key (ignored by Git)
├── .gitignore           # Excludes .env, __pycache__/, *.pyc, and .venv/
└── README.md            # Project documentation
```

## Technologies Used

- Python
- Google Gemini API (`gemini-3.8-flash`)
- Google GenAI SDK (`google-genai`)
- Python-dotenv (`python-dotenv`)
- Python standard library (`json`, `re`, `collections`, `pathlib`, `unittest`)
- VS Code

## Setup Instructions

1. Install Python (3.10+).
2. Install the required libraries:

```bash
pip install google-genai python-dotenv
```

3. Create a `.env` file in the project root.
4. Add your Gemini API key (never commit `.env` to Git):

```text
GEMINI_API_KEY=your_api_key_here
```

## Week 2: TicketPilot — Multi-Tool Triage Agent

### The Three Tools (`tools.py`)

All three tools are exposed to Gemini via `types.FunctionDeclaration` inside `ticket_pilot_tool` and executed through the safe `execute_tool(name, args)` dispatcher (which returns structured error dicts instead of crashing on unknown tool names or bad arguments).

1. **`lookup_order_status(order_id)`**
   - Preserves Week 1 orders `A123`–`A127` (plus Week 2 edge-case orders `A128`–`A130`) and the original `{"found": True/False, ...}` return contract.
   - Normalizes order IDs (`.strip().upper()`) so inputs like `"a123"` match `"A123"`.

2. **`classify_ticket_category(ticket_text, subject="")`**
   - Deterministically classifies each ticket into **exactly one mandatory category**: `billing`, `shipping`, `bug`, or `other`.
   - Returns additive secondary metadata (never replacing `category`):
     - `additional_label`: `refund_request`, `duplicate_charge`, `order_status`, `damaged_item`, `general_inquiry`, or `application_error`
     - `priority`: `low`, `medium`, or `high`
     - `matched_keywords`: trigger keywords that matched the ticket
     - `suggested_action`: concise next step for handling the ticket
   - Distinguishes `duplicate_charge` (duplicate or multiple pending card charges, without recommending an order lookup when no order ID is provided) from `refund_request` (genuine refund, return, or cancellation requests).

3. **`check_refund_eligibility(order_id, reason="")`**
   - Evaluates mock business rules against `orders`:
     - **Not found / invalid ID:** ineligible (`order_not_found` / `invalid_order_id`).
     - **`Cancelled`:** ineligible (`already_cancelled`); reports prior `payment_status`.
     - **`Processing`:** eligible (`eligible_for_cancellation_refund`) for full cancellation refund.
     - **`Shipped` / `Out for delivery`:** ineligible (`in_transit`) until delivered.
     - **`Delivered` + damaged/defective/wrong-item reason:** eligible for exception review (`eligible_exception_review`), even past the standard window.
     - **`Delivered` within 14-day return window:** eligible (`eligible_within_window`).
     - **`Delivered` past 14-day return window:** ineligible (`window_expired`).
     - **Missing delivery age or unrecognized status:** ineligible (`manual_review_required`).

### How the Multi-Round Tool-Calling Loop Works

In `ticket_pilot.py`, `triage_ticket()` processes each ticket with a fresh conversation history so tickets never leak context into one another:

1. Builds a `types.GenerateContentConfig` with `SYSTEM_INSTRUCTION` (role, responsibilities, and grounding boundaries) and `tools=[ticket_pilot_tool]`.
2. Keeps that `config` attached to **every** `client.models.generate_content(...)` call across all rounds.
3. When Gemini returns `function_calls`:
   - Appends `response.candidates[0].content` **verbatim** to preserve the model's function-call turn.
   - Executes all requested tool calls in that turn via `execute_tool()`.
   - Logs each call's round number, name, arguments, and result.
   - Validates that `classify_ticket_category`'s `category` is strictly one of `billing`, `shipping`, `bug`, or `other`.
   - Bundles all `types.Part.from_function_response(...)` parts from the turn into a single `user` message and sends it back so Gemini can continue reasoning.
4. When Gemini responds with no further `function_calls`, extracts `response.text` as the drafted customer reply and marks the ticket `completed`.

### Five-Round Safety Limit

- Each ticket is strictly capped at **`MAX_ROUNDS = 5`** tool-calling rounds.
- If Gemini is still requesting tool calls after round 5, TicketPilot logs a `[WARNING]`, stops immediately without making a 6th API call, sets `status="max_rounds_reached"`, and returns a safe non-fabricated fallback reply indicating human review is required.
- Verified offline using a mocked client that continuously requests tool calls (confirms exactly 5 calls).

### Running TicketPilot (Week 2)

```bash
python ticket_pilot.py
```

For each of the 14 tickets in `tickets.json`, TicketPilot prints:
- Ticket ID, processing status, and rounds used (`X/5`)
- Suggested category (`billing` | `shipping` | `bug` | `other` | `None`)
- Additional label, priority, matched keywords, and suggested action
- Every tool called with its round number, JSON arguments, and JSON result
- Drafted customer reply (or an unavailability notice when an API error/skip occurred)
- Error details (when applicable)
- A final `BATCH SUMMARY` separating processing statuses from valid ticket categories

### Running Offline Tests & Checks

No Gemini API key or network calls are required for these checks:

```bash
# Run offline regression tests (covers T-105 duplicate_charge fix, schema
# distinction, T-101 refund_request guard, and mocked TicketPilot flow)
python -m unittest -v test_regressions.py

# Syntax checks
python -m py_compile tools.py ticket_pilot.py test_regressions.py
```

### Error Handling & Known Limitations

#### Error Handling
- Ticket categories are strictly constrained to `billing`, `shipping`, `bug`, `other`, or `None`. **API failures are never recorded as ticket categories.**
- Error details are stored in `error_message` (never placed into `drafted_reply`).
- Processing outcomes use six dedicated statuses:
  - `completed` — finished normally with a drafted reply
  - `max_rounds_reached` — stopped safely at round 5
  - `api_error` — non-quota API error (e.g., `503 Service Unavailable`)
  - `rate_limited` — temporary `429` rate limit (logs warning and continues batch)
  - `quota_exhausted` — daily `429` quota exhaustion (stops all further Gemini API calls)
  - `skipped_quota_exhausted` — remaining tickets skipped after daily quota exhaustion

#### First Live Batch Result & Known Limitations
- **Partial live batch completion:** In our first live batch run against Gemini, only **7 of 14** tickets completed successfully due to Gemini `503` and `429` API errors. All 14 tickets have **not** yet completed in a single live run.
- **No automatic retry/backoff:** Transient `503` or per-minute `429` errors are recorded and handled gracefully without crashing, rather than retried automatically.
- **Mock data & deterministic rules:** Orders in `tools.py` are in-memory mock records, and `classify_ticket_category()` uses deterministic keyword precedence (not an ML classifier).
- **Review correction applied:** After reviewing `T-105` (two pending card charges after failed payments, no order ID), classification was refined from `refund_request` to `duplicate_charge`, `suggested_action` no longer recommends an order lookup when no order ID exists, and the Gemini-facing schema description for `classify_ticket_category` was updated accordingly.
- **Console output only:** Results are printed to stdout and are not automatically persisted to a report file.
- **No `requirements.txt`:** Dependencies (`google-genai`, `python-dotenv`) are documented here and installed manually.

---

## Week 1: Order Tracking AI Agent (`main.py`)

Preserved untouched as the Week 1 interactive CLI project.

### Features
- Gemini API integration
- AI-powered function calling
- Order status lookup
- Customer information retrieval
- Expected delivery information
- Invalid order ID handling
- Simulated order database (`A123`–`A127`)

### Running Week 1

```bash
python main.py
```

### Example

**User:** What is the status of order A123?

**AI Response:**
- Customer: Rahul
- Status: Shipped
- Expected Delivery: Tomorrow

## Learning Objective

Understand how Large Language Models (LLMs) interact with external Python functions through single-turn function calling (Week 1) and multi-round, tool-orchestrated agent loops with safety caps, error handling, and regression testing (Week 2).

## Author

Adarsh
