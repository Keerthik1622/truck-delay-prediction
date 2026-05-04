"""
Extractor: pulls data from MySQL + PostgreSQL and merges them.

Usage:
    from ml_pipeline.etl.extractor import extract
    df = extract(cfg, use_mock=False)
"""
import os
import pandas as pd

from ml_pipeline.etl.db_connector import DBConnector, generate_mock_truck_data
from ml_pipeline.utils.logger import get_logger

logger = get_logger(__name__)


def extract(db_cfg: dict, use_mock: bool = False) -> pd.DataFrame:
    """
    Extract raw data from MySQL and PostgreSQL, then merge on shipment_id.

    Parameters
    ----------
    db_cfg   : dict  — the 'databases' section from config.yaml
    use_mock : bool  — if True, use synthetic data (no DB required)

    Returns
    -------
    pd.DataFrame : merged raw dataset
    """
    # ── Use mock data if requested or if MOCK_DATA env var is set ────────────
    if use_mock or os.getenv("MOCK_DATA", "false").lower() == "true":
        logger.info("Using MOCK data (no database connection required)")
        return generate_mock_truck_data(n_rows=5000)

    # ── Real database extraction ─────────────────────────────────────────────
    logger.info("Starting data extraction from MySQL and PostgreSQL...")

    with DBConnector(db_cfg) as conn:
        # Test both connections first — fail early with a clear message
        status = conn.test_connections()
        failed = [db for db, ok in status.items() if not ok]
        if failed:
            raise ConnectionError(
                f"Cannot connect to: {', '.join(failed)}. "
                f"Check your .env file and network access.\n"
                f"Tip: set MOCK_DATA=true in .env to use synthetic data instead."
            )

        df_mysql = conn.fetch_mysql()
        df_pg    = conn.fetch_postgres()

    # ── Merge on shipment_id ─────────────────────────────────────────────────
    join_key = db_cfg["postgres"].get("join_key", "shipment_id")
    df = df_mysql.merge(df_pg, on=join_key, how="left")
    logger.info(
        f"Merge complete: {len(df_mysql):,} MySQL rows × "
        f"{len(df_pg):,} PG rows → {len(df):,} merged rows"
    )

    # ── Basic sanity checks ──────────────────────────────────────────────────
    null_pct = df.isnull().mean()
    high_null = null_pct[null_pct > 0.5]
    if not high_null.empty:
        logger.warning(
            f"Columns with >50% nulls after merge: {high_null.to_dict()}\n"
            f"Check that the join key '{join_key}' exists in both tables."
        )

    return df
