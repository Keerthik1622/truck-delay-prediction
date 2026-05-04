"""
Transformer: clean and engineer features from raw extracted data.

Feature engineering adds:
  - Temporal: hour, day_of_week, is_weekend, is_night_shift
  - Distance binning
  - Derived: cargo_density_proxy, driver_truck_age_ratio
  - One-hot encoding of categoricals
"""
import pandas as pd
import numpy as np

from ml_pipeline.utils.logger import get_logger

logger = get_logger(__name__)


def transform(df: pd.DataFrame, target_col: str = "delay_flag") -> pd.DataFrame:
    """
    Full transformation pipeline.

    Parameters
    ----------
    df         : raw merged DataFrame from extractor
    target_col : name of the binary target column

    Returns
    -------
    pd.DataFrame : fully processed, model-ready DataFrame
    """
    logger.info(f"Starting transformation on {len(df):,} rows, {df.shape[1]} columns")
    df = df.copy()

    # ── 1. Drop rows where target is missing ─────────────────────────────────
    before = len(df)
    df = df.dropna(subset=[target_col])
    dropped = before - len(df)
    if dropped:
        logger.warning(f"Dropped {dropped:,} rows with missing target '{target_col}'")

    # ── 2. Parse dates ────────────────────────────────────────────────────────
    if "scheduled_time" in df.columns:
        df["scheduled_time"] = pd.to_datetime(df["scheduled_time"], errors="coerce")
        df["hour"]        = df["scheduled_time"].dt.hour
        df["day_of_week"] = df["scheduled_time"].dt.dayofweek      # 0=Mon, 6=Sun
        df["is_weekend"]  = (df["day_of_week"] >= 5).astype(int)
        df["is_night"]    = (
            (df["hour"] >= 22) | (df["hour"] <= 5)
        ).astype(int)
        df.drop(columns=["scheduled_time"], inplace=True)

    if "date" in df.columns:
        df.drop(columns=["date"], inplace=True)

    # ── 3. Distance binning ───────────────────────────────────────────────────
    if "distance_km" in df.columns:
        df["distance_bin"] = pd.cut(
            df["distance_km"],
            bins=[0, 100, 300, 600, 1500, 99999],
            labels=["very_short", "short", "medium", "long", "very_long"],
        )

    # ── 4. Feature engineering ────────────────────────────────────────────────
    if {"truck_age_years", "driver_experience"}.issubset(df.columns):
        # high value = old truck with inexperienced driver (risk factor)
        df["truck_age_driver_risk"] = (
            df["truck_age_years"] / (df["driver_experience"] + 1)
        ).round(3)

    if {"cargo_weight_kg", "distance_km"}.issubset(df.columns):
        df["weight_per_km"] = (
            df["cargo_weight_kg"] / (df["distance_km"] + 1)
        ).round(3)

    # ── 5. Handle missing values ──────────────────────────────────────────────
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if target_col in num_cols:
        num_cols.remove(target_col)
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())

    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    for col in cat_cols:
         if df[col].dtype.name == "category":
            df[col] = df[col].cat.add_categories("Unknown")
            df[col] = df[col].fillna("Unknown")

    # ── 6. Drop identifier columns ────────────────────────────────────────────
    id_cols = [c for c in df.columns if "id" in c.lower() or "name" in c.lower()]
    df.drop(columns=[c for c in id_cols if c != target_col], inplace=True)

    # ── 7. One-hot encode categoricals ───────────────────────────────────────
    cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
    if cat_cols:
        df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
        logger.info(f"One-hot encoded: {cat_cols}")

    # ── 8. Cast booleans to int ───────────────────────────────────────────────
    bool_cols = df.select_dtypes(include=["bool"]).columns
    df[bool_cols] = df[bool_cols].astype(int)

    # ── 9. Final type safety ──────────────────────────────────────────────────
    df[target_col] = df[target_col].astype(int)

    logger.info(
        f"Transformation complete: {len(df):,} rows, {df.shape[1]} columns | "
        f"delay rate = {df[target_col].mean():.1%}"
    )
    return df
