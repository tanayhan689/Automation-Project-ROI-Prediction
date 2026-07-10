"""
models.py
=========
Training, evaluation and persistence for the ROI prediction models.
Three models are compared: Ridge, Random Forest, Gradient Boosting.
"""

import numpy as np
import pandas as pd
import joblib
import os
from typing import Dict, Tuple

from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import cross_val_score, KFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)


# ── Model definitions ──────────────────────────────────────────────────────────

def get_models() -> Dict[str, object]:
    """Return dict of named sklearn-compatible estimator pipelines."""
    return {
        "Ridge Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model",  Ridge(alpha=10.0)),
        ]),
        "Random Forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=42,
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=5,
            subsample=0.8,
            random_state=42,
        ),
    }


# ── Training & evaluation ──────────────────────────────────────────────────────

def evaluate_models(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cv: int = 5,
    verbose: bool = True,
) -> pd.DataFrame:
    """
    Cross-validate all models and return a summary DataFrame.
    Metrics: MAE, RMSE, R².
    """
    models = get_models()
    kf = KFold(n_splits=cv, shuffle=True, random_state=42)
    results = []

    for name, model in models.items():
        mae_scores  = -cross_val_score(model, X_train, y_train, cv=kf, scoring="neg_mean_absolute_error")
        rmse_scores = np.sqrt(-cross_val_score(model, X_train, y_train, cv=kf, scoring="neg_mean_squared_error"))
        r2_scores   = cross_val_score(model, X_train, y_train, cv=kf, scoring="r2")

        results.append({
            "Model":    name,
            "MAE":      mae_scores.mean(),
            "MAE_std":  mae_scores.std(),
            "RMSE":     rmse_scores.mean(),
            "RMSE_std": rmse_scores.std(),
            "R2":       r2_scores.mean(),
            "R2_std":   r2_scores.std(),
        })
        if verbose:
            print(f"  {name:25s}  MAE={mae_scores.mean():.2f}±{mae_scores.std():.2f}  "
                  f"RMSE={rmse_scores.mean():.2f}  R²={r2_scores.mean():.3f}")

    return pd.DataFrame(results).sort_values("R2", ascending=False).reset_index(drop=True)


def train_final_model(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    model_name: str = "Gradient Boosting",
) -> object:
    """Fit the chosen model on the full training set and return it."""
    model = get_models()[model_name]
    model.fit(X_train, y_train)
    return model


def test_set_metrics(model, X_test: pd.DataFrame, y_test: np.ndarray) -> Dict:
    """Compute MAE, RMSE, R² on a held-out test set."""
    y_pred = model.predict(X_test)
    return {
        "MAE":  mean_absolute_error(y_test, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_test, y_pred)),
        "R2":   r2_score(y_test, y_pred),
        "y_pred": y_pred,
        "y_test": y_test,
    }


# ── Feature importance ─────────────────────────────────────────────────────────

def get_feature_importance(model, feature_names) -> pd.DataFrame:
    """
    Extract feature importances from tree-based models.
    Falls back to coefficient magnitude for linear models.
    """
    estimator = model
    # Unwrap Pipeline if needed
    if hasattr(model, "named_steps"):
        estimator = model.named_steps.get("model", model)

    if hasattr(estimator, "feature_importances_"):
        importances = estimator.feature_importances_
    elif hasattr(estimator, "coef_"):
        importances = np.abs(estimator.coef_)
    else:
        raise ValueError("Model does not expose feature importances or coefficients.")

    return (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


# ── Persistence ────────────────────────────────────────────────────────────────

def save_model(model, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    print(f"Model saved → {path}")


def load_model(path: str):
    return joblib.load(path)
