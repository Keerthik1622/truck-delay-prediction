"""
Unit tests for the truck delay ML pipeline.
Run: pytest tests/ -v
"""
import pytest
import pandas as pd
import numpy as np
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from ml_pipeline.etl.db_connector  import generate_mock_truck_data
from ml_pipeline.etl.transformer   import transform
from ml_pipeline.etl.loader        import load, load_processed


# ── Fixtures ──────────────────────────────────────────────────────────────────
@pytest.fixture
def raw_df():
    return generate_mock_truck_data(n_rows=200, seed=0)

@pytest.fixture
def clean_df(raw_df):
    return transform(raw_df)


# ── Mock data tests ───────────────────────────────────────────────────────────
class TestMockData:
    def test_shape(self, raw_df):
        assert len(raw_df) == 200
        assert "shipment_id" in raw_df.columns

    def test_target_exists(self, raw_df):
        assert "delay_flag" in raw_df.columns
        assert raw_df["delay_flag"].isin([0, 1]).all()

    def test_delay_rate_reasonable(self, raw_df):
        rate = raw_df["delay_flag"].mean()
        assert 0.1 < rate < 0.9, f"Delay rate {rate:.2f} is unrealistic"

    def test_no_negative_distance(self, raw_df):
        assert (raw_df["distance_km"] >= 0).all()


# ── Transformer tests ─────────────────────────────────────────────────────────
class TestTransformer:
    def test_feature_engineering(self, clean_df):
        assert "hour" in clean_df.columns
        assert "is_weekend" in clean_df.columns
        assert "truck_age_driver_risk" in clean_df.columns

    def test_no_object_columns(self, clean_df):
        obj_cols = clean_df.select_dtypes("object").columns.tolist()
        assert obj_cols == [], f"Object columns remain: {obj_cols}"

    def test_no_missing_values(self, clean_df):
        null_counts = clean_df.isnull().sum()
        assert null_counts.sum() == 0, f"Nulls found:\n{null_counts[null_counts>0]}"

    def test_target_is_binary(self, clean_df):
        assert clean_df["delay_flag"].isin([0, 1]).all()

    def test_no_shipment_id(self, clean_df):
        id_cols = [c for c in clean_df.columns if "shipment_id" in c.lower()]
        assert id_cols == [], "shipment_id should be dropped"


# ── Loader tests ──────────────────────────────────────────────────────────────
class TestLoader:
    def test_save_and_load_parquet(self, clean_df, tmp_path):
        path = str(tmp_path / "test_data.parquet")
        load(clean_df, output_path=path)
        df_loaded = load_processed(path)
        assert len(df_loaded) == len(clean_df)
        assert list(df_loaded.columns) == list(clean_df.columns)

    def test_save_and_load_csv(self, clean_df, tmp_path):
        path = str(tmp_path / "test_data.csv")
        load(clean_df, output_path=path)
        df_loaded = load_processed(path)
        assert len(df_loaded) == len(clean_df)

    def test_unsupported_format(self, clean_df, tmp_path):
        path = str(tmp_path / "test_data.xlsx")
        with pytest.raises(ValueError):
            load(clean_df, output_path=path)
