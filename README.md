# Ticket Triage — Hybrid Classical + Claude API

A support-ticket triage system combining a fast, free classical classifier with the
Claude API for summarization, sentiment, and draft replies — with a confidence-based
human-in-the-loop queue for tickets the classifier isn't sure about. Part of a 5-project
portfolio; see [Project 1 (churn-pipeline)](https://github.com/HitaloUzan/churn-pipeline)
for the end-to-end ML pipeline this one builds on.

## 1. Business problem

A support team receiving hundreds of tickets a day needs each one routed to the right
queue and prioritized correctly — but running every ticket through an LLM is slower and
costlier than necessary when a cheap classical model already gets most of them right.
This project splits the work: a classical classifier handles routing at near-zero cost
and gives a confidence score for free; Claude is reserved for what classical models
can't do — summarizing the ticket, judging customer sentiment, drafting a reply, and
flagging when the classical routing looks wrong. Tickets the classifier is unsure about
go to a human review queue instead of being auto-routed on a guess.

## 2. Architecture

```mermaid
flowchart LR
    A[Raw ticket\nsubject + body] --> B[Clean & filter to English\nsrc/pipeline/]
    B --> C[Classical classifier\nTF-IDF + Logistic Regression\nqueue + priority + confidence]
    C -->|confidence >= 0.39
calibrated| D[Claude API\nsummary, sentiment,\nsuggested reply, rationale]
    C -->|confidence < 0.39| E[Human review queue
+ conformal shortlist of queues]
    D --> F[FastAPI\n/classify /suggest-response /review-queue]
    E --> F
    F --> G[Docker]
    G --> H[Cloud Run\n(manifest ready, not yet deployed)]
```

## 3. Stack and why

| Tool | Why |
|---|---|
| **TF-IDF + Logistic Regression** | Cheap, fast, and gives a `predict_proba` confidence score for free — the signal the human-in-the-loop threshold runs on. An LLM asked to self-report confidence wouldn't give a comparably calibrated number. |
| **Claude API (`claude-haiku-4-5`)** | Structured output via `messages.parse()` + Pydantic for summary/sentiment/reply/rationale. Haiku chosen over Sonnet after measuring real cost/latency — see ADR-004. |
| **FastAPI + Pydantic** | `/classify`, `/suggest-response`, `/review-queue` — the classical and LLM layers are separate endpoints so a client can call only what it needs. |
| **Docker (multi-stage)** | Same pattern as Project 1 — packaging for CI/deploy, not something that needs to run locally day-to-day (the API runs directly via `uvicorn` for local dev). |
| **GitHub Actions** | Lint (ruff) → test (pytest, with the Claude API mocked) → Docker build on every push. |

## 4. Results

**Classical classifier** (`models/metrics.json`, 9,537 train / 2,385 test tickets):

| Target | Classes | Accuracy | Macro F1 | Majority-class baseline |
|---|---|---|---|---|
| `queue` | 10 | 41.0% | 0.383 | 28.6% |
| `priority` | 3 | 51.3% | 0.502 | 41.5% |

Both beat their majority-class baseline by a real margin (+12.4pp / +9.8pp), but neither
is reliable enough to trust blindly — which is exactly why the confidence-based human
review queue exists (ADR-005) rather than auto-routing every ticket.

**Calibrated routing (ADR-011)** — the review threshold is no longer read off the test
set. It is calibrated on 5-fold out-of-fold probabilities from the training split: the
lowest confidence at which auto-routed tickets keep a **95% lower bound of 75%
accuracy**. That lands at **0.39**; on the untouched test set, **16.1% of tickets are
auto-routed at 76.8% accuracy**, while the rest would only have hit 34.2%.

Tickets sent to review don't arrive empty-handed: a **split-conformal prediction set**
(α = 0.20) lists the queues that contain the right one with ~80% probability. On the test
set the promise holds — **80.0% coverage with 3.4 queues on average instead of 10**.

![Conformal coverage on the test set](docs/figures/ticket_conformal.png)

| Accuracy vs. coverage by threshold | Accuracy per queue |
|---|---|
| ![](docs/figures/ticket_threshold.png) | ![](docs/figures/ticket_queues.png) |

**Claude API cost/latency** (`claude-haiku-4-5`, measured against the real API):
**837 input tokens, 237 output tokens, ~3.95s latency, ≈$0.0020/ticket → ≈$2.02 per
1,000 tickets processed.**

**API latency**, `/classify` (classical only, no network call), 100 sequential requests
after warmup: **p50 = 3.35ms, p95 = 4.06ms**. `/suggest-response` is network-bound by
the Claude API call itself (~4s per ticket, per the cost measurement above).

**Real example from development** — the classifier misclassified a password-reset
ticket as `Customer Service` / `low` priority (confidence 0.22, correctly routed to
review). Claude's independent `classification_rationale` caught the same mistake:

> "The classical model's assignment to Customer Service with low priority does not fit
> this ticket. This is a critical account access issue... This warrants Technical
> Support or Account Recovery queue at high or urgent priority, not low-priority
> Customer Service."

This is the hybrid design's value in practice, not just in theory — see ADR-003.

## 5. How to run locally

```bash
# 1. Setup
python -m venv .venv
source .venv/Scripts/activate      # Windows Git Bash
pip install -r requirements-dev.txt

# 2. Add your Anthropic API key
cp .env.example .env
# edit .env and set ANTHROPIC_API_KEY=sk-ant-...

# 3. Train the classical classifiers (writes models/classifier.joblib + models/metrics.json)
python -m src.model.classifier

# 4. Run the API
uvicorn api.main:app --app-dir src --reload
# → http://127.0.0.1:8000/docs for interactive Swagger UI

# 5. Tests + lint (Claude API is mocked in tests — no API key or network needed)
pytest tests/ -v
ruff check src/ tests/
```

**Run with Docker instead** (uses the already-trained classifier committed in `models/`):

```bash
docker build -t ticket-triage-api .
docker run -p 8080:8080 -e ANTHROPIC_API_KEY=sk-ant-... ticket-triage-api
curl http://localhost:8080/health
```

Example flow — classify, then get Claude's summary/reply, then check the review queue:

```bash
curl -X POST http://localhost:8080/classify \
  -H "Content-Type: application/json" \
  -d '{"subject": "Cannot access my account", "body": "I reset my password yesterday but now I am locked out and getting invalid credentials errors."}'
# {"queue": "Customer Service", "priority": "low", "confidence": 0.2238, "needs_review": true,
#  "candidate_queues": ["Customer Service", "Technical Support", "Product Support", ...]}

curl -X POST http://localhost:8080/suggest-response \
  -H "Content-Type: application/json" \
  -d '{"subject": "Cannot access my account", "body": "I reset my password yesterday but now I am locked out and getting invalid credentials errors.", "predicted_queue": "Customer Service", "predicted_priority": "low"}'

curl http://localhost:8080/review-queue
```

## 6. Live deploy

Not deployed yet. `Dockerfile` and `deploy/cloudrun.yaml` are ready (with
`ANTHROPIC_API_KEY` wired to GCP Secret Manager, never a plain env var — ADR-009); local
Docker is the current verification path.

## 7. Limitations and next steps

- **Classifier ceiling (~41% queue accuracy)**: this is a genuinely hard 10-class
  problem from text alone — see ADR-005/ADR-011 for the accuracy-vs-threshold trade-off.
  The hybrid design exists precisely because this ceiling is real, not despite it.
- **In-memory review queue** (ADR-008): resets on restart, not shared across instances.
  Fine for a portfolio demo; a real deployment would move this to SQLite/Postgres.
- **No auth on the API**: open endpoints, fine for a demo, not for production.
- **English only** (ADR-001): the dataset is bilingual; German support is a natural
  extension not attempted here.
- **Cost scales linearly with Claude calls**: at ~$2/1,000 tickets, a queue processing
  100K tickets/month would cost ~$200/month in Claude API spend alone — worth weighing
  against calling Claude only for tickets below the confidence threshold instead of
  every ticket, as a future optimization.
- **Next step**: deploy to Cloud Run using `deploy/cloudrun.yaml` and link the live
  endpoint here.
