"""
Trainer: trains multiple models, tracks with MLflow, selects the best one.

Models trained: Random Forest, XGBoost, LightGBM
Tracking: MLflow (experiment name from config)
Output: saves best model + feature columns to outputs/
"""
import os
import json
import joblib
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    classification_report, confusion_matrix,
)
from sklearn.preprocessing import StandardScaler
import xgboost as xgb
import lightgbm as lgb

from ml_pipeline.utils.logger import get_logger

logger = get_logger(__name__)


# ── Model registry ────────────────────────────────────────────────────────────
def _build_models() -> dict:
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=10,
            min_samples_split=5, random_state=42, n_jobs=-1
        ),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=6,
            use_label_encoder=False, eval_metric="logloss",
            random_state=42, n_jobs=-1
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=6,
            random_state=42, n_jobs=-1, verbose=-1
        ),
    }


# ── Main training function ────────────────────────────────────────────────────
def train(
    df: pd.DataFrame,
    target_col: str = "delay_flag",
    experiment_name: str = "truck_delay_prediction",
    model_output: str = "outputs/model.pkl",
    feature_output: str = "outputs/feature_cols.json",
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict:
    """
    Train all models, log to MLflow, save the best model to disk.

    Returns a results dict with metrics for all models.
    """
    os.makedirs("outputs", exist_ok=True)
    mlflow.set_experiment(experiment_name)

    # ── Feature / target split ────────────────────────────────────────────────
    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Sanitise XGBoost column name restriction
    X.columns = [str(c).replace("[", "").replace("]", "").replace("<", "") for c in X.columns]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    logger.info(
        f"Train: {len(X_train):,} rows | Test: {len(X_test):,} rows | "
        f"Features: {X_train.shape[1]} | Delay rate: {y.mean():.1%}"
    )

    models  = _build_models()
    cv      = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    results = {}
    best_f1, best_name, best_model = 0.0, None, None

    for name, model in models.items():
        logger.info(f"Training {name}...")
        with mlflow.start_run(run_name=name):
            # Cross-validation
            cv_f1 = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)

            # Final fit on full training set
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            y_prob = model.predict_proba(X_test)[:, 1]

            metrics = {
                "cv_f1_mean":  float(cv_f1.mean()),
                "cv_f1_std":   float(cv_f1.std()),
                "test_accuracy": float(accuracy_score(y_test, y_pred)),
                "test_f1":       float(f1_score(y_test, y_pred)),
                "test_auc":      float(roc_auc_score(y_test, y_prob)),
            }

            # Log to MLflow
            mlflow.log_params(model.get_params())
            mlflow.log_metrics(metrics)
            mlflow.sklearn.log_model(model, name)

            results[name] = metrics
            logger.info(
                f"  {name} → CV F1: {cv_f1.mean():.3f} ± {cv_f1.std():.3f} | "
                f"Test AUC: {metrics['test_auc']:.3f}"
            )

            # Track best model
            if metrics["test_f1"] > best_f1:
                best_f1, best_name, best_model = metrics["test_f1"], name, model

    # ── Save best model ───────────────────────────────────────────────────────
    joblib.dump(best_model, model_output)
    with open(feature_output, "w") as f:
        json.dump(list(X_train.columns), f)

    logger.info(
        f"\n{'='*50}\n"
        f"Best model: {best_name} | Test F1: {best_f1:.3f}\n"
        f"Saved to: {model_output}\n"
        f"{'='*50}"
    )

    # ── Print full report for best model ──────────────────────────────────────
    y_pred_best = best_model.predict(X_test)
    logger.info(f"\nClassification report ({best_name}):\n"
                + classification_report(y_test, y_pred_best,
                                        target_names=["On Time", "Delayed"]))

    results["best_model"] = best_name
    results["feature_cols"] = list(X_train.columns)
    return results
