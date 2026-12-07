"""FastAPI app: classical classifier + Claude triage + human-in-the-loop queue."""

import itertools
import json
import logging
import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request

from api.schemas import (
    ClassifyResponse,
    HealthResponse,
    MetricsResponse,
    ReviewQueueItem,
    SuggestResponseInput,
    SuggestResponseOutput,
    TicketInput,
)
from llm.client import TriageError, get_client, triage_ticket
from model.calibration import prediction_set
from pipeline.routing import ROUTING, needs_human_review

ROOT = Path(__file__).resolve().parents[2]
load_dotenv(ROOT / ".env")

CLASSIFIER_PATH = ROOT / "models" / "classifier.joblib"
METRICS_PATH = ROOT / "models" / "metrics.json"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("ticket-triage-api")

state = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["classifier"] = None
    state["metrics"] = None
    state["claude_client"] = None
    state["review_queue"] = []
    state["ticket_id_counter"] = itertools.count(1)

    if CLASSIFIER_PATH.exists():
        state["classifier"] = joblib.load(CLASSIFIER_PATH)
        logger.info(f"Classifier loaded from {CLASSIFIER_PATH}")
    else:
        logger.warning(f"No classifier found at {CLASSIFIER_PATH} — /classify will return 503")

    if METRICS_PATH.exists():
        with open(METRICS_PATH) as f:
            state["metrics"] = json.load(f)

    if os.environ.get("ANTHROPIC_API_KEY"):
        state["claude_client"] = get_client()
        logger.info("Claude client configured")
    else:
        logger.warning("ANTHROPIC_API_KEY not set — /suggest-response will return 503")

    yield
    state.clear()


app = FastAPI(
    title="Ticket Triage API",
    description="Hybrid support-ticket triage: classical classifier + Claude API + human-in-the-loop review.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    duration_ms = round((time.perf_counter() - start) * 1000, 2)
    logger.info(
        json.dumps(
            {
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
            }
        )
    )
    response.headers["X-Process-Time-Ms"] = str(duration_ms)
    return response


@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        classifier_loaded=state["classifier"] is not None,
        claude_configured=state["claude_client"] is not None,
    )


@app.get("/metrics", response_model=MetricsResponse)
def metrics():
    if state["metrics"] is None:
        raise HTTPException(status_code=503, detail="Metrics not available — classifier not trained yet")
    return MetricsResponse(classifier=state["metrics"])


@app.post("/classify", response_model=ClassifyResponse)
def classify(ticket: TicketInput):
    if state["classifier"] is None:
        raise HTTPException(
            status_code=503, detail="Classifier not loaded — run src/model/classifier.py first"
        )

    text = f"{ticket.subject}\n\n{ticket.body}".strip()
    X = pd.Series([text])

    queue_pipeline = state["classifier"]["queue"]
    priority_pipeline = state["classifier"]["priority"]

    queue_proba = queue_pipeline.predict_proba(X)[0]
    queue_pred = queue_pipeline.classes_[queue_proba.argmax()]
    confidence = float(queue_proba.max())

    priority_pred = priority_pipeline.predict(X)[0]

    review = needs_human_review(confidence)
    candidates = prediction_set(queue_proba, queue_pipeline.classes_, ROUTING["conformal_qhat"])

    if review:
        ticket_id = next(state["ticket_id_counter"])
        state["review_queue"].append(
            ReviewQueueItem(
                ticket_id=ticket_id,
                subject=ticket.subject,
                body=ticket.body,
                predicted_queue=str(queue_pred),
                predicted_priority=str(priority_pred),
                confidence=round(confidence, 4),
                candidate_queues=candidates,
            )
        )

    return ClassifyResponse(
        queue=str(queue_pred),
        priority=str(priority_pred),
        confidence=round(confidence, 4),
        needs_review=review,
        candidate_queues=candidates,
    )


@app.post("/suggest-response", response_model=SuggestResponseOutput)
def suggest_response(payload: SuggestResponseInput):
    if state["claude_client"] is None:
        raise HTTPException(status_code=503, detail="Claude API not configured — set ANTHROPIC_API_KEY")

    text = f"{payload.subject}\n\n{payload.body}".strip()
    result = triage_ticket(
        state["claude_client"],
        ticket_text=text,
        predicted_queue=payload.predicted_queue,
        predicted_priority=payload.predicted_priority,
    )

    if isinstance(result, TriageError):
        raise HTTPException(
            status_code=503, detail=f"Claude triage failed ({result.error_type}): {result.detail}"
        )

    return SuggestResponseOutput(
        summary=result.summary,
        sentiment=result.sentiment,
        suggested_response=result.suggested_response,
        classification_rationale=result.classification_rationale,
        classification_agrees=result.classification_agrees,
    )


@app.get("/review-queue", response_model=list[ReviewQueueItem])
def review_queue():
    return state["review_queue"]
