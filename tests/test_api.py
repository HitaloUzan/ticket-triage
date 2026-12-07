import pytest
from fastapi.testclient import TestClient

import api.main as main_module
from api.main import app
from llm.schemas import TriageResult

VALID_TICKET = {
    "subject": "Cannot access my account after password reset",
    "body": (
        "I reset my password yesterday following the email instructions, but now I am "
        "completely locked out. I've tried three times and keep getting an invalid "
        "credentials error."
    ),
}


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_health(client):
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["classifier_loaded"] is True


def test_classify_returns_queue_priority_confidence(client):
    response = client.post("/classify", json=VALID_TICKET)
    assert response.status_code == 200
    body = response.json()
    assert isinstance(body["queue"], str)
    assert isinstance(body["priority"], str)
    assert 0.0 <= body["confidence"] <= 1.0
    assert isinstance(body["needs_review"], bool)
    assert body["queue"] in body["candidate_queues"] or body["candidate_queues"] == []


def test_classify_rejects_empty_body(client):
    response = client.post("/classify", json={"subject": "x", "body": ""})
    assert response.status_code == 422


def test_low_confidence_ticket_lands_in_review_queue(client):
    classify_response = client.post("/classify", json=VALID_TICKET)
    body = classify_response.json()

    queue_response = client.get("/review-queue")
    items = queue_response.json()

    if body["needs_review"]:
        assert any(item["body"] == VALID_TICKET["body"] for item in items)


def test_suggest_response_uses_mocked_claude_client(client, monkeypatch):
    fake_result = TriageResult(
        summary="Customer locked out after password reset.",
        sentiment="frustrated",
        suggested_response="We're escalating this now.",
        classification_rationale="Fits the predicted queue.",
        classification_agrees=True,
    )
    monkeypatch.setattr(main_module, "triage_ticket", lambda *args, **kwargs: fake_result)
    main_module.state["claude_client"] = object()  # non-None sentinel; the call itself is mocked

    payload = {**VALID_TICKET, "predicted_queue": "Technical Support", "predicted_priority": "high"}
    response = client.post("/suggest-response", json=payload)

    assert response.status_code == 200
    body = response.json()
    assert body["sentiment"] == "frustrated"
    assert body["classification_agrees"] is True


def test_suggest_response_503_when_claude_not_configured(client, monkeypatch):
    monkeypatch.setitem(main_module.state, "claude_client", None)

    payload = {**VALID_TICKET, "predicted_queue": "Technical Support", "predicted_priority": "high"}
    response = client.post("/suggest-response", json=payload)

    assert response.status_code == 503


def test_metrics_returns_classifier_report(client):
    response = client.get("/metrics")
    assert response.status_code == 200
    body = response.json()
    assert "queue" in body["classifier"]
    assert "priority" in body["classifier"]
