"""Claude API layer for ticket triage: summary, sentiment, suggested reply,
and a check on the classical classifier's prediction.

Model choice (see docs/decisions.md ADR-004): claude-haiku-4-5. This is a
high-volume, per-ticket call — Haiku's $1/$5 per MTok pricing keeps
cost-per-1000-tickets low, and structured output (Pydantic schema) removes
the need for a stronger model just to get reliable JSON shape.
"""

import logging

import anthropic
from pydantic import BaseModel

from llm.prompts import CURRENT_SYSTEM_PROMPT
from llm.schemas import TriageResult

logger = logging.getLogger("llm-client")

DEFAULT_MODEL = "claude-haiku-4-5"
MAX_TOKENS = 1024
REQUEST_TIMEOUT_SECONDS = 20.0
MAX_RETRIES = 2


class TriageError(BaseModel):
    """Returned instead of TriageResult when the Claude call fails after retries.

    Callers route this to the human review queue rather than raising —
    an LLM outage should degrade the pipeline, not take it down.
    """

    error_type: str
    detail: str


def get_client() -> anthropic.Anthropic:
    return anthropic.Anthropic(max_retries=MAX_RETRIES, timeout=REQUEST_TIMEOUT_SECONDS)


def _build_user_prompt(ticket_text: str, predicted_queue: str, predicted_priority: str) -> str:
    return (
        f"Ticket:\n{ticket_text}\n\n"
        f"Classical model prediction — queue: {predicted_queue}, priority: {predicted_priority}\n\n"
        "Triage this ticket."
    )


def triage_ticket(
    client: anthropic.Anthropic,
    ticket_text: str,
    predicted_queue: str,
    predicted_priority: str,
    model: str = DEFAULT_MODEL,
) -> TriageResult | TriageError:
    user_prompt = _build_user_prompt(ticket_text, predicted_queue, predicted_priority)

    try:
        response = client.messages.parse(
            model=model,
            max_tokens=MAX_TOKENS,
            system=CURRENT_SYSTEM_PROMPT,
            messages=[{"role": "user", "content": user_prompt}],
            output_format=TriageResult,
        )
    except anthropic.RateLimitError as exc:
        logger.warning(f"Claude rate limited: {exc}")
        return TriageError(error_type="rate_limit", detail=str(exc))
    except anthropic.APITimeoutError as exc:
        logger.warning(f"Claude request timed out: {exc}")
        return TriageError(error_type="timeout", detail=str(exc))
    except anthropic.APIStatusError as exc:
        logger.error(f"Claude API error {exc.status_code}: {exc.message}")
        return TriageError(error_type="api_error", detail=f"{exc.status_code}: {exc.message}")
    except anthropic.APIConnectionError as exc:
        logger.error(f"Claude connection error: {exc}")
        return TriageError(error_type="connection_error", detail=str(exc))

    if response.parsed_output is None:
        logger.error("Claude returned no parseable structured output")
        return TriageError(error_type="parse_error", detail="No parsed_output on response")

    return response.parsed_output
