# Architecture Decision Records

## ADR-001: Scope to English tickets only

The dataset is bilingual (en/de, see `notebooks/01_eda.ipynb`). Mixing multi-language
classification into a project whose core question is "classical model + LLM + human
review" would conflate two different problems. English is kept (11,922 of 20,000
rows); German is documented as a natural extension, not attempted.

## ADR-002: Dataset choice — rejected the roadmap's primary dataset

The roadmap's primary suggestion (`Customer Support Ticket Dataset`) was checked first
and rejected: 100% of its `Ticket Description` rows contain the literal, unsubstituted
placeholder `{product_purchased}` — the text is templated, not organic. Since this
project's core value is Claude actually reading and reasoning about ticket content
(summary, sentiment, suggested reply), synthetic boilerplate text would make that
demonstration hollow. The alternative (`Customer IT Support`, `dataset-tickets-multi-lang-4-20k.csv`)
has real, varied text, a `queue`/`priority`/`type` label set, and a ground-truth `answer`
field from a human agent — used here for narrative comparison, not as training data.

## ADR-003: Classical classifier first, LLM adds — not replaces

`src/model/classifier.py` (TF-IDF + Logistic Regression) runs first and produces both a
`queue`/`priority` prediction **and** a confidence score (`predict_proba` max) — the
signal the human-in-the-loop threshold is built on (ADR-005). Claude is not asked to
reclassify from scratch; it receives the classical prediction and is asked to summarize,
judge sentiment, draft a reply, and say whether the classical prediction actually fits
the ticket. Two reasons to keep it this way rather than "let the LLM do everything":

1. **Cost/latency at volume.** The classifier costs ~0ms and $0 marginal per ticket;
   Claude costs ~4s and ~$0.002 per ticket (ADR-004). Running the LLM only where its
   summary/reply/judgment adds value — every ticket, in this design — while still using
   the free classifier's confidence score to decide what needs a human, is cheaper than
   asking the LLM to also produce a calibrated confidence score itself.
2. **Validated in testing, not just in theory.** In a live test during development, the
   classifier misclassified a password-reset ticket as `Customer Service`/`low` priority
   (confidence 0.22, correctly routed to review) — and Claude's independent
   `classification_rationale` caught the same mistake, explaining it should have been
   Technical Support at high priority. That agreement/disagreement signal is exactly
   what a 100%-LLM system would forgo, since there would be no independent classical
   prediction to check against.

## ADR-004: claude-haiku-4-5, not Sonnet — measured, not assumed

Measured directly against the real API during development (single sample ticket,
`claude-haiku-4-5`, structured output via `messages.parse`): **837 input tokens, 237
output tokens, ~3.95s latency, ≈$0.0020/ticket → ≈$2.02 per 1,000 tickets** at Haiku's
$1/$5 per-MTok pricing. Sonnet-tier pricing is ~3x on input and output alike, which
would put the same workload at roughly $6/1,000 tickets for a task (structured
classification + short summary + short draft reply) that doesn't need Sonnet's deeper
reasoning — Haiku's output was coherent and its `classification_rationale` correctly
caught a real classifier misclassification (ADR-003) with no signs of a quality
shortfall for this task shape. Haiku is the right default for a high-volume, per-ticket
support queue; Sonnet would be the right choice if ticket volume were much lower or the
suggested response needed higher-stakes reasoning (e.g., legal/financial disputes).

## ADR-005: Confidence threshold (0.40) chosen from the real probability distribution, not a round number

`src/pipeline/routing.py` routes a ticket to human review when the classifier's max
`predict_proba` is below 0.40. This wasn't picked arbitrarily — the actual distribution
on the held-out test set was measured first:

| Threshold | % auto-routed | Accuracy above threshold | Accuracy below (review) |
|---|---|---|---|
| 0.25 | 58.2% | 50.3% | 28.1% |
| 0.35 | 22.3% | 68.9% | 33.0% |
| **0.40** | **15.3%** | **78.3%** | **34.3%** |
| 0.45 | 12.0% | 85.7% | 34.9% |

0.40 was chosen as the point where auto-routed accuracy (78%) is meaningfully trustworthy
without shrinking the auto-routed share to a token 10-12%.

**Superseded by ADR-011**: reading the threshold off the same test set used to report
its accuracy leaks the test set into a model decision.

## ADR-006: One joblib artifact for both classifiers

`models/classifier.joblib` holds a dict of two full sklearn Pipelines (`queue`,
`priority`), each bundling its own TF-IDF vectorizer + Logistic Regression. Same
reasoning as the churn project's single-pipeline approach: no separate preprocessing
step to keep in sync between training and the API.

## ADR-007: Structured output via `messages.parse()` + Pydantic, not forced tool use

`src/llm/client.py` uses `client.messages.parse(..., output_format=TriageResult)`
(Pydantic model) rather than a forced `tool_choice`. Both approaches are supported by
the Anthropic API; `messages.parse()` was chosen because it validates the response
against the schema automatically and returns a typed object (`response.parsed_output`)
with no manual JSON parsing — less code, one less place to introduce a bug.

## ADR-008: In-memory review queue — a documented limitation, not an oversight

`state["review_queue"]` is a plain Python list held in FastAPI app state — it resets on
every restart and isn't shared across multiple API instances. This is a deliberate
scope cut for a portfolio project: the roadmap's core ask is the triage logic
(classifier → confidence → Claude → routing), not a production queue backend. Moving to
SQLite or Postgres is a one-line-of-reasoning next step, noted in the README, not
implemented here to avoid adding a persistence layer with no corresponding project
requirement to exercise it.

## ADR-009: `ANTHROPIC_API_KEY` never enters the image or the repo

The key lives in a local `.env` (gitignored) for development and would come from GCP
Secret Manager in `deploy/cloudrun.yaml` for a real deploy — never as a plain
Dockerfile `ENV`, never committed. `.env.example` documents the expected variable name
without a real value.

## ADR-010: Python 3.14 as the dev environment

Same situation as the churn-pipeline project: only Python 3.14.4 is installed in this
environment, and every dependency here (fastapi, pandas, scikit-learn, anthropic,
pydantic) resolved prebuilt `cp314` wheels with no compilation issues. `Dockerfile` uses
the matching `python:3.14-slim` base image.


## ADR-011: Calibrated threshold + conformal prediction sets, fitted without the test set

Two changes to the human-in-the-loop routing, both fitted on 5-fold out-of-fold
probabilities from the training split (`src/model/calibration.py`), so the test set is
only ever used to report:

1. **Risk-controlled threshold.** Instead of eyeballing a sweep, the requirement is
   stated up front — auto-routed tickets must have ≥75% accuracy with 95% confidence —
   and the threshold is the lowest one whose one-sided Clopper-Pearson lower bound
   clears it, scanning from high to low (fixed-sequence testing, as in Learn-then-Test).
   Result: 0.39. Test set: 16.1% auto-routed at 76.8% accuracy.
2. **Split-conformal prediction sets** (LAC score, α = 0.20). For a ticket going to a
   human, `/classify` returns `candidate_queues`: every queue whose probability is above
   the calibrated cut. Test set: 80.0% coverage, 3.4 queues on average (3.75 for review
   tickets) out of 10.

Why out-of-fold rather than a separate calibration split: carving 25% off training cost
2.5pp of queue accuracy (41.0% → 38.5%). Out-of-fold probabilities keep the final model
trained on all data; the guarantee becomes approximate rather than exact, and the test
set confirms it holds (80.0% for a promised 80%).

Implemented with numpy/scipy rather than MAPIE: the logic is ~40 lines and keeping it
explicit is the point of the demo; MAPIE's `SplitConformalClassifier` is the drop-in
if this grows (APS/RAPS scores, Mondrian per-queue coverage).
