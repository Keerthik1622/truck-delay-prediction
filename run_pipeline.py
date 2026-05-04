"""
Master pipeline runner — runs ETL → Training end-to-end.

Usage:
    # With mock data (no database needed — perfect for Lightning.ai):
    MOCK_DATA=true python run_pipeline.py

    # With real databases:
    python run_pipeline.py

    # Force mock data via flag:
    python run_pipeline.py --mock
"""
import os
import sys
import time
import argparse
import yaml

# Allow running from project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ml_pipeline.etl.extractor  import extract
from ml_pipeline.etl.transformer import transform
from ml_pipeline.etl.loader     import load, load_processed
from ml_pipeline.modeling.trainer import train
from ml_pipeline.utils.logger   import get_logger

logger = get_logger(__name__)


def load_config(path="config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)


def run_pipeline(use_mock: bool = False):
    start = time.time()
    cfg   = load_config()
    logger.info("=" * 60)
    logger.info("TRUCK DELAY PREDICTION — ML PIPELINE")
    logger.info("=" * 60)

    # ── Step 1: Extract ───────────────────────────────────────────────────────
    logger.info("\n[1/4] EXTRACTING DATA...")
    raw_df = extract(cfg["databases"], use_mock=use_mock)
    logger.info(f"      → {len(raw_df):,} rows extracted")

    # ── Step 2: Transform ─────────────────────────────────────────────────────
    logger.info("\n[2/4] TRANSFORMING DATA...")
    clean_df = transform(raw_df, target_col=cfg["data"]["target_column"])
    logger.info(f"      → {len(clean_df):,} rows, {clean_df.shape[1]} features")

    # ── Step 3: Load ──────────────────────────────────────────────────────────
    logger.info("\n[3/4] SAVING PROCESSED DATA...")
    saved_path = load(clean_df, output_path=cfg["data"]["processed_path"])
    logger.info(f"      → Saved to {saved_path}")

    # ── Step 4: Train ─────────────────────────────────────────────────────────
    logger.info("\n[4/4] TRAINING MODELS...")
    results = train(
        clean_df,
        target_col=cfg["data"]["target_column"],
        experiment_name=cfg["mlflow"]["experiment_name"],
        model_output=cfg["model"]["output_path"],
        feature_output=cfg["model"]["feature_cols_path"],
        test_size=cfg["data"]["test_size"],
        random_state=cfg["data"]["random_state"],
    )

    elapsed = time.time() - start
    logger.info("\n" + "=" * 60)
    logger.info(f"PIPELINE COMPLETE in {elapsed:.1f}s")
    logger.info(f"Best model : {results['best_model']}")
    logger.info(f"Model saved: {cfg['model']['output_path']}")
    logger.info("\nNext step  : python deployment/flask_app.py")
    logger.info("=" * 60)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Truck Delay ML Pipeline")
    parser.add_argument(
        "--mock", action="store_true",
        help="Use synthetic data (no database required)"
    )
    args = parser.parse_args()

    # Also respect MOCK_DATA env variable
    use_mock = args.mock or os.getenv("MOCK_DATA", "false").lower() == "true"
    run_pipeline(use_mock=use_mock)
