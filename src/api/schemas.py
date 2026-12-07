"""Pydantic request/response schemas for the ticket triage API."""

from pydantic import BaseModel, Field


class TicketInput(BaseModel):
    subject: str = Field("", description="Ticket subject line, may be empty")
    body: str = Field(..., min_length=1, description="Ticket body text")

    model_config = {
        "json_schema_extra": {
            "example": {
                "subject": "Cannot access my account after password reset",
                "body": (
                    "I reset my password yesterday following the email instructions, but now I am "
                    "completely locked out. I've tried three times and keep getting an invalid "
                    "credentials error. I have an important presentation tomorrow morning and need "
                    "access to my files urgently."
                ),
            }
        }
    }


class ClassifyResponse(BaseModel):
    queue: str
    priority: str
    confidence: float
    needs_review: bool
    candidate_queues: list[str] = Field(
        default_factory=list,
        description="Conformal prediction set: contains the true queue ~80% of the time (ADR-011)",
    )


class SuggestResponseInput(BaseModel):
    subject: str = Field("")
    body: str = Field(..., min_length=1)
    predicted_queue: str
    predicted_priority: str


class SuggestResponseOutput(BaseModel):
    summary: str
    sentiment: str
    suggested_response: str
    classification_rationale: str
    classification_agrees: bool


class ReviewQueueItem(BaseModel):
    ticket_id: int
    subject: str
    body: str
    predicted_queue: str
    predicted_priority: str
    confidence: float
    candidate_queues: list[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    status: str
    classifier_loaded: bool
    claude_configured: bool


class MetricsResponse(BaseModel):
    classifier: dict
