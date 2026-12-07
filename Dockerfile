# --- builder: install deps into a venv so the final stage stays slim ---
FROM python:3.14-slim AS builder

WORKDIR /app

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# --- final: runtime image, no compilers/build tools ---
FROM python:3.14-slim

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY src/ src/
COPY models/classifier.joblib models/classifier.joblib
COPY models/metrics.json models/metrics.json
COPY models/routing.json models/routing.json

RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8080
ENV PYTHONPATH=/app/src

# ANTHROPIC_API_KEY must be passed at runtime (docker run -e ANTHROPIC_API_KEY=...)
# for /suggest-response to work — never baked into the image. See README.
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8080"]
