"""Structured output schema for the Claude triage call.

Used as the `output_format` for `client.messages.parse()` — the API enforces
this shape server-side, so `response.parsed_output` is always a valid
`TriageResult` (or the call raises before returning).
"""

from typing import Literal

from pydantic import BaseModel, Field


class TriageResult(BaseModel):
    summary: str = Field(
        ..., description="1-2 sentence summary of the ticket, for a human agent skimming a queue"
    )
    sentiment: Literal["positive", "neutral", "negative", "frustrated"]
    suggested_response: str = Field(
        ..., description="Draft reply to the customer, professional and specific to the ticket"
    )
    classification_rationale: str = Field(
        ...,
        description="Why the predicted queue/priority does or doesn't fit this ticket's content",
    )
    classification_agrees: bool = Field(
        ..., description="Whether Claude agrees with the classical model's predicted queue"
    )
