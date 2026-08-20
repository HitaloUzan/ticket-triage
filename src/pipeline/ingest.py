"""Data ingestion for the multilingual IT support ticket dataset."""

from pathlib import Path

import pandas as pd

RAW_DATA_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "dataset-tickets-multi-lang-4-20k.csv"


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw ticket CSV as-is (multilingual, unfiltered)."""
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. Copy it from Downloads\\Datasets\\Customer IT Support\\ "
            "into data/raw/ first."
        )
    return pd.read_csv(path)
