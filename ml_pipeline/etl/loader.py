"""
Loader: saves processed data to disk as Parquet (fast) or CSV (portable).
"""
import os
import pandas as pd
from ml_pipeline.utils.logger import get_logger

logger = get_logger(__name__)


def load(df: pd.DataFrame, output_path: str = "data/processed/truck_data.parquet") -> str:
    """
    Save the processed DataFrame to disk.
    Parquet is used by default — smaller and much faster than CSV.

    Returns the absolute path of the saved file.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    ext = os.path.splitext(output_path)[-1].lower()

    if ext == ".parquet":
        df.to_parquet(output_path, index=False)
    elif ext == ".csv":
        df.to_csv(output_path, index=False)
    else:
        raise ValueError(f"Unsupported format '{ext}'. Use .parquet or .csv")

    size_mb = os.path.getsize(output_path) / (1024 * 1024)
    logger.info(f"Saved {len(df):,} rows → {output_path} ({size_mb:.2f} MB)")
    return os.path.abspath(output_path)


def load_processed(path: str = "data/processed/truck_data.parquet") -> pd.DataFrame:
    """Load the processed dataset back from disk."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Processed data not found at '{path}'. Run the ETL pipeline first."
        )
    ext = os.path.splitext(path)[-1].lower()
    df = pd.read_parquet(path) if ext == ".parquet" else pd.read_csv(path)
    logger.info(f"Loaded {len(df):,} rows from '{path}'")
    return df
