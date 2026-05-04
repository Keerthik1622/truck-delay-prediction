"""
Database connector for MySQL and PostgreSQL.

Supports:
  - Real DB connections via SQLAlchemy (production)
  - Mock/synthetic data generation (for testing on Lightning.ai without a DB)

Usage:
    from ml_pipeline.etl.db_connector import DBConnector
    conn = DBConnector(cfg["databases"])
    df_mysql = conn.fetch_mysql()
    df_pg    = conn.fetch_postgres()
"""
import os
import pandas as pd
import numpy as np
from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError

from ml_pipeline.utils.logger import get_logger

logger = get_logger(__name__)


# ──────────────────────────────────────────────────────────────────────────────
# Mock data generator (use when you don't have real databases)
# ──────────────────────────────────────────────────────────────────────────────
def generate_mock_truck_data(n_rows: int = 5000, seed: int = 42) -> pd.DataFrame:
    """
    Generate realistic synthetic truck shipment data.
    Covers both MySQL (shipment facts) and PostgreSQL (route info) columns.
    Call this when MOCK_DATA=true in your .env or when DB is unreachable.
    """
    rng = np.random.default_rng(seed)
    n = n_rows

    truck_types   = ["Small", "Medium", "Large", "Refrigerated"]
    route_types   = ["Urban", "Highway", "Rural", "Mixed"]
    weather_conds = ["Clear", "Rain", "Fog", "Snow", "Windy"]
    origins       = ["Mumbai", "Delhi", "Chennai", "Kolkata", "Pune", "Hyderabad"]
    destinations  = ["Bangalore", "Ahmedabad", "Jaipur", "Lucknow", "Surat", "Nagpur"]

    shipment_ids = [f"SHP{str(i).zfill(6)}" for i in range(n)]

    # ── MySQL table: truck_shipments ──────────────────────────────────────────
    distances   = rng.integers(50, 3000, n)
    hours       = rng.integers(0, 24, n)
    dow         = rng.integers(0, 7, n)
    truck_age   = rng.integers(0, 15, n)
    driver_exp  = rng.integers(1, 25, n)
    cargo_wt    = rng.uniform(500, 20000, n)

    mysql_df = pd.DataFrame({
        "shipment_id":      shipment_ids,
        "scheduled_time":   pd.date_range("2022-01-01", periods=n, freq="1h"),
        "distance_km":      distances,
        "truck_type":       rng.choice(truck_types, n),
        "truck_age_years":  truck_age,
        "driver_experience":driver_exp,
        "cargo_weight_kg":  cargo_wt.round(1),
        "origin_city":      rng.choice(origins, n),
        "weather_condition":rng.choice(weather_conds, n),
    })

    # ── PostgreSQL table: route_info ──────────────────────────────────────────
    traffic     = rng.uniform(0.1, 1.0, n)
    road_quality= rng.choice(["Poor", "Average", "Good", "Excellent"], n)

    pg_df = pd.DataFrame({
        "shipment_id":      shipment_ids,
        "destination_city": rng.choice(destinations, n),
        "route_type":       rng.choice(route_types, n),
        "traffic_index":    traffic.round(2),
        "road_quality":     road_quality,
        "num_stops":        rng.integers(0, 8, n),
    })

    # ── Merge & create realistic target label ────────────────────────────────
    df = mysql_df.merge(pg_df, on="shipment_id")

    # delay probability is a function of real features (not purely random)
    delay_score = (
        0.25 * (df["distance_km"] > 1000).astype(int)
        + 0.20 * df["traffic_index"]
        + 0.15 * (df["weather_condition"].isin(["Rain", "Fog", "Snow"])).astype(int)
        + 0.15 * (df["truck_age_years"] > 8).astype(int)
        + 0.10 * (df["road_quality"] == "Poor").astype(int)
        + 0.10 * (df["driver_experience"] < 3).astype(int)
        + 0.05 * rng.uniform(0, 1, n)          # noise
    )
    df["delay_flag"] = (delay_score > 0.45).astype(int)

    logger.info(
        f"Mock data generated: {n} rows | "
        f"delay rate = {df['delay_flag'].mean():.1%}"
    )
    return df


# ──────────────────────────────────────────────────────────────────────────────
# Real database connector
# ──────────────────────────────────────────────────────────────────────────────
class DBConnector:
    """
    Connects to MySQL and PostgreSQL using SQLAlchemy.
    Falls back to mock data automatically if MOCK_DATA=true in .env
    or if connection fails and ALLOW_MOCK_FALLBACK=true.
    """

    def __init__(self, db_cfg: dict):
        self.cfg = db_cfg
        self._mysql_engine = None
        self._pg_engine = None

    # ── Engine factories ──────────────────────────────────────────────────────
    def _get_mysql_engine(self):
        if self._mysql_engine is None:
            c = self.cfg["mysql"]
            url = (
                f"mysql+pymysql://{c['user']}:{c['password']}"
                f"@{c['host']}:{c['port']}/{c['database']}"
                f"?charset=utf8mb4"
            )
            self._mysql_engine = create_engine(url, pool_pre_ping=True)
            logger.info(f"MySQL engine created → {c['host']}/{c['database']}")
        return self._mysql_engine

    def _get_postgres_engine(self):
        if self._pg_engine is None:
            c = self.cfg["postgres"]
            url = (
                f"postgresql+psycopg2://{c['user']}:{c['password']}"
                f"@{c['host']}:{c['port']}/{c['database']}"
            )
            self._pg_engine = create_engine(url, pool_pre_ping=True)
            logger.info(f"PostgreSQL engine created → {c['host']}/{c['database']}")
        return self._pg_engine

    # ── Fetch methods ─────────────────────────────────────────────────────────
    def fetch_mysql(self, query: str | None = None) -> pd.DataFrame:
        """
        Fetch truck_shipments table from MySQL.
        Pass a custom SQL query or leave None to fetch the whole table.
        """
        table = self.cfg["mysql"]["table"]
        sql   = query or f"SELECT * FROM {table}"
        try:
            engine = self._get_mysql_engine()
            with engine.connect() as conn:
                df = pd.read_sql(text(sql), conn)
            logger.info(f"MySQL: fetched {len(df):,} rows from '{table}'")
            return df
        except OperationalError as e:
            logger.error(f"MySQL connection failed: {e}")
            raise

    def fetch_postgres(self, query: str | None = None) -> pd.DataFrame:
        """
        Fetch route_info table from PostgreSQL.
        Pass a custom SQL query or leave None to fetch the whole table.
        """
        table = self.cfg["postgres"]["table"]
        sql   = query or f"SELECT * FROM {table}"
        try:
            engine = self._get_postgres_engine()
            with engine.connect() as conn:
                df = pd.read_sql(text(sql), conn)
            logger.info(f"PostgreSQL: fetched {len(df):,} rows from '{table}'")
            return df
        except OperationalError as e:
            logger.error(f"PostgreSQL connection failed: {e}")
            raise

    def test_connections(self) -> dict:
        """Test both connections and return status dict."""
        results = {"mysql": False, "postgres": False}
        for db_name, fetch_fn in [("mysql", self.fetch_mysql), ("postgres", self.fetch_postgres)]:
            try:
                fetch_fn(query="SELECT 1")
                results[db_name] = True
                logger.info(f"{db_name.upper()} connection: OK")
            except Exception as e:
                logger.warning(f"{db_name.upper()} connection: FAILED — {e}")
        return results

    def close(self):
        """Dispose all engine connection pools."""
        if self._mysql_engine:
            self._mysql_engine.dispose()
        if self._pg_engine:
            self._pg_engine.dispose()
        logger.info("All database connections closed.")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
