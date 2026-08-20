from unittest.mock import MagicMock

import anthropic
import httpx

from llm.client import TriageError, triage_ticket
from llm.schemas import TriageResult


def _fake_parsed_response(**overrides):
    defaults = dict(
        summary="Customer locked out after password reset.",
        sentiment="frustrated",
        suggested_response="We're looking into this now.",
        classification_rationale="Queue fits: authentication issue.",
        classification_agrees=True,
    )
    defaults.update(overrides)
    response = MagicMock()
    response.parsed_output = TriageResult(**defaults)
    return response


def test_triage_ticket_returns_parsed_result_on_success():
    client = MagicMock()
    client.messages.parse.return_value = _fake_parsed_response()

    result = triage_ticket(
        client, "ticket text", predicted_queue="Technical Support", predicted_priority="high"
    )

    assert isinstance(result, TriageResult)
    assert result.sentiment == "frustrated"
    assert result.classification_agrees is True


def test_triage_ticket_returns_error_when_parsed_output_is_none():
    client = MagicMock()
    response = MagicMock()
    response.parsed_output = None
    client.messages.parse.return_value = response

    result = triage_ticket(client, "ticket text", predicted_queue="Billing", predicted_priority="low")

    assert isinstance(result, TriageError)
    assert result.error_type == "parse_error"


def test_triage_ticket_handles_rate_limit_error():
    client = MagicMock()
    fake_response = httpx.Response(429, request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"))
    client.messages.parse.side_effect = anthropic.RateLimitError(
        "rate limited", response=fake_response, body=None
    )

    result = triage_ticket(client, "ticket text", predicted_queue="Billing", predicted_priority="low")

    assert isinstance(result, TriageError)
    assert result.error_type == "rate_limit"


def test_triage_ticket_handles_timeout_error():
    client = MagicMock()
    fake_request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    client.messages.parse.side_effect = anthropic.APITimeoutError(request=fake_request)

    result = triage_ticket(client, "ticket text", predicted_queue="Billing", predicted_priority="low")

    assert isinstance(result, TriageError)
    assert result.error_type == "timeout"


def test_triage_ticket_handles_connection_error():
    client = MagicMock()
    fake_request = httpx.Request("POST", "https://api.anthropic.com/v1/messages")
    client.messages.parse.side_effect = anthropic.APIConnectionError(request=fake_request)

    result = triage_ticket(client, "ticket text", predicted_queue="Billing", predicted_priority="low")

    assert isinstance(result, TriageError)
    assert result.error_type == "connection_error"
