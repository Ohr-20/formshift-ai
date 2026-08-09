"""Train, evaluate, and export the compact decision models."""

from __future__ import annotations

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score, accuracy_score

from .schema import FEATURES


def _export_tree(tree) -> dict:
    raw = tree.tree_
    return {
        "left": raw.children_left.tolist(), "right": raw.children_right.tolist(),
        "feature": raw.feature.tolist(), "threshold": raw.threshold.tolist(),
        "value": raw.value[:, 0, 0].tolist(),
    }


def train_models(frame: pd.DataFrame, model_dir: Path, export_path: Path) -> dict:
    frame = frame.sort_values("week_index")
    cut = int(len(frame) * .80)
    train, test = frame.iloc[:cut], frame.iloc[cut:]
    X_train, X_test = train[FEATURES], test[FEATURES]

    progress = GradientBoostingRegressor(
        n_estimators=90, learning_rate=.055, max_depth=3, min_samples_leaf=24,
        subsample=.82, loss="huber", random_state=42,
    ).fit(X_train, train["progress_score"])
    adherence = GradientBoostingClassifier(
        n_estimators=85, learning_rate=.055, max_depth=3, min_samples_leaf=28,
        subsample=.84, random_state=42,
    ).fit(X_train, train["high_adherence"])

    progress_pred = progress.predict(X_test)
    adherence_prob = adherence.predict_proba(X_test)[:, 1]
    metrics = {
        "rows": int(len(frame)), "train_rows": int(len(train)), "test_rows": int(len(test)),
        "progress_mae": round(float(mean_absolute_error(test["progress_score"], progress_pred)), 3),
        "progress_r2": round(float(r2_score(test["progress_score"], progress_pred)), 3),
        "adherence_roc_auc": round(float(roc_auc_score(test["high_adherence"], adherence_prob)), 3),
        "adherence_accuracy": round(float(accuracy_score(test["high_adherence"], adherence_prob >= .5)), 3),
        "split": "chronological 80/20 by simulated week index",
    }
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(progress, model_dir / "progress_model.joblib")
    joblib.dump(adherence, model_dir / "adherence_model.joblib")
    (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    prior = float(np.clip(adherence.init_.class_prior_[1], 1e-8, 1 - 1e-8))
    compact = {
        "version": "1.0.0", "features": FEATURES, "metrics": metrics,
        "progress": {
            "base": float(progress.init_.constant_[0, 0]), "learning_rate": progress.learning_rate,
            "trees": [_export_tree(t[0]) for t in progress.estimators_],
        },
        "adherence": {
            "base": float(np.log(prior / (1 - prior))), "learning_rate": adherence.learning_rate,
            "trees": [_export_tree(t[0]) for t in adherence.estimators_],
        },
    }
    export_path.parent.mkdir(parents=True, exist_ok=True)
    export_path.write_text(json.dumps(compact, separators=(",", ":")), encoding="utf-8")
    return metrics

