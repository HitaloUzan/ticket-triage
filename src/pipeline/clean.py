"""Cleaning steps for the IT support ticket dataset.

Known data quality notes (documented in docs/decisions.md):
- Dataset is multilingual (en/de); this project scopes to English only (ADR-001).
- ~8.7% of English rows have a null `subject` — body carries enough signal on its
  own (mean 376 chars), so subject is filled with "" rather than dropping the row.
- `answer` (the human agent's real reply) is null for a handful of rows; kept
  nullable since it's only used for comparison, not required by the pipeline.
"""

import pandas as pd

TEXT_COLUMNS = ["subject", "body", "answer"]
KEEP_COLUMNS = ["subject", "body", "text", "answer", "type", "queue", "priority"]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    df = df[df["language"] == "en"].drop(columns=["language"])
    df = df.dropna(subset=["body"])
    df["subject"] = df["subject"].fillna("")

    df["text"] = (df["subject"] + "\n\n" + df["body"]).str.strip()

    df = df[KEEP_COLUMNS]
    df = df.reset_index(drop=True)
    df.index.name = "ticket_id"

    return df
