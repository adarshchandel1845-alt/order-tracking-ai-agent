"""Offline regression tests for TicketPilot (zero Gemini API calls)."""

from __future__ import annotations

import json
import unittest
from pathlib import Path
from types import SimpleNamespace

from google.genai import types

import ticket_pilot
import tools

TICKETS_PATH = Path(__file__).resolve().parent / "tickets.json"


def _load_ticket(ticket_id: str) -> dict:
    with TICKETS_PATH.open("r", encoding="utf-8") as file:
        tickets = json.load(file)
    for ticket in tickets:
        if ticket.get("ticket_id") == ticket_id:
            return ticket
    raise AssertionError(f"Ticket {ticket_id} not found in tickets.json")


class TicketClassificationRegressionTests(unittest.TestCase):
    """Regression coverage for T-105 duplicate_charge classification and schema."""

    def test_t105_duplicate_charge_classification(self) -> None:
        ticket = _load_ticket("T-105")
        self.assertIsNone(ticket["order_id"])

        result = tools.classify_ticket_category(
            ticket_text=ticket["body"],
            subject=ticket["subject"],
        )

        self.assertEqual(result["category"], "billing")
        self.assertEqual(result["additional_label"], "duplicate_charge")
        self.assertNotEqual(result["additional_label"], "refund_request")
        self.assertEqual(result["priority"], "high")
        self.assertIn("duplicate_charge", tools.ADDITIONAL_LABELS)

        action_lower = result["suggested_action"].lower()
        self.assertIn("pending payment authorisations", action_lower)
        self.assertIn("transaction references", action_lower)
        self.assertNotIn("look up", action_lower)
        self.assertNotIn("order", action_lower)
        self.assertNotIn("refund eligibility", action_lower)

    def test_t105_through_ticket_pilot_mock(self) -> None:
        ticket = _load_ticket("T-105")
        state = {"round": 0}

        class MockModels:
            def generate_content(self, model, contents, config):
                state["round"] += 1
                if state["round"] == 1:
                    return SimpleNamespace(
                        function_calls=[
                            SimpleNamespace(
                                name="classify_ticket_category",
                                args={
                                    "ticket_text": ticket["body"],
                                    "subject": ticket["subject"],
                                },
                            )
                        ],
                        candidates=[
                            SimpleNamespace(
                                content=types.Content(
                                    role="model",
                                    parts=[types.Part.from_text(text="classifying")],
                                )
                            )
                        ],
                        text=None,
                    )
                return SimpleNamespace(
                    function_calls=None,
                    candidates=[],
                    text=(
                        "We understand your concern about the two pending card "
                        "charges after your failed payment attempts. Please share "
                        "the transaction references so we can investigate the "
                        "pending authorisations."
                    ),
                )

        result = ticket_pilot.triage_ticket(
            ticket=ticket,
            client=SimpleNamespace(models=MockModels()),
        )

        self.assertEqual(result["status"], "completed")
        self.assertEqual(result["category"], "billing")
        self.assertEqual(result["additional_label"], "duplicate_charge")
        self.assertEqual(result["priority"], "high")
        self.assertEqual(result["rounds_used"], 2)
        self.assertEqual(len(result["tool_calls"]), 1)
        self.assertNotIn("look up", result["suggested_action"].lower())

    def test_t101_still_refund_request(self) -> None:
        ticket = _load_ticket("T-101")
        result = tools.classify_ticket_category(
            ticket_text=ticket["body"],
            subject=ticket["subject"],
        )

        self.assertEqual(result["category"], "billing")
        self.assertEqual(result["additional_label"], "refund_request")
        self.assertEqual(result["priority"], "medium")

    def test_classify_ticket_tool_schema_distinction(self) -> None:
        schema_desc = tools.classify_ticket_tool["description"].lower()

        sdk_declarations = {
            decl.name: decl
            for decl in tools.ticket_pilot_tool.function_declarations
        }
        sdk_desc = sdk_declarations["classify_ticket_category"].description.lower()

        for desc in (schema_desc, sdk_desc):
            self.assertIn("duplicate_charge", desc)
            self.assertIn("duplicate or multiple pending charges", desc)
            self.assertIn("billing", desc)
            self.assertIn("refund_request", desc)
            self.assertIn("genuine refund, return, or cancellation", desc)
            self.assertIn("do not recommend an order lookup", desc)
            self.assertIn("no order id", desc)


if __name__ == "__main__":
    unittest.main()
