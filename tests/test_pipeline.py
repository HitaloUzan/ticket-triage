import pandas as pd
import pytest

from pipeline.clean import clean
from pipeline.routing import CONFIDENCE_THRESHOLD, needs_human_review


@pytest.fixture
def raw_df():
    return pd.DataFrame(
        {
            "subject": ["Login issue", None, "Billing question"],
            "body": ["Cannot log in to my account.", "Server is down.", "Why was I charged twice?"],
            "answer": ["We fixed it.", None, "Refund issued."],
            "type": ["Incident", "Incident", "Request"],
            "queue": ["Technical Support", "IT Support", "Billing and Payments"],
            "priority": ["high", "high", "medium"],
            "language": ["en", "de", "en"],
        }
    )


def test_clean_filters_to_english_only(raw_df):
    cleaned = clean(raw_df)
    assert len(cleaned) == 2
    assert "language" not in cleaned.columns


def test_clean_fills_null_subject_with_empty_string(raw_df):
    en_only = raw_df[raw_df["language"] == "en"].reset_index(drop=True)
    cleaned = clean(pd.concat([en_only, raw_df[raw_df["language"] == "de"]]))
    assert cleaned["subject"].notna().all()


def test_clean_combines_subject_and_body_into_text(raw_df):
    cleaned = clean(raw_df)
    row = cleaned.iloc[0]
    assert row["subject"] in row["text"]
    assert row["body"] in row["text"]


def test_needs_human_review_below_threshold():
    assert needs_human_review(CONFIDENCE_THRESHOLD - 0.01) is True


def test_needs_human_review_at_or_above_threshold():
    assert needs_human_review(CONFIDENCE_THRESHOLD) is False
    assert needs_human_review(CONFIDENCE_THRESHOLD + 0.1) is False
