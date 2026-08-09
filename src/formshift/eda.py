"""Create reproducible EDA tables and figures."""

from pathlib import Path
import json
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .schema import FEATURES


def run_eda(frame: pd.DataFrame, reports_dir: Path) -> dict:
    figures = reports_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", palette="crest")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7))
    sns.histplot(frame, x="progress_score", hue="high_adherence", bins=30, ax=axes[0])
    axes[0].set_title("Progress signal by adherence outcome")
    sample = frame.sample(min(3500, len(frame)), random_state=42)
    sns.scatterplot(data=sample, x="plan_intensity", y="progress_score",
                    hue="sleep_hours", alpha=.45, s=16, ax=axes[1])
    axes[1].set_title("Non-linear intensity × recovery relationship")
    fig.tight_layout()
    fig.savefig(figures / "target_relationships.png", dpi=150)
    plt.close(fig)

    corr = frame[FEATURES + ["progress_score", "high_adherence"]].corr(numeric_only=True)
    fig, ax = plt.subplots(figsize=(11, 8))
    sns.heatmap(corr, cmap="vlag", center=0, ax=ax)
    ax.set_title("Feature and target correlation audit")
    fig.tight_layout()
    fig.savefig(figures / "correlation_audit.png", dpi=150)
    plt.close(fig)

    summary = {
        "rows": int(len(frame)), "columns": int(len(frame.columns)),
        "missing_cells": int(frame.isna().sum().sum()),
        "duplicate_rows": int(frame.duplicated().sum()),
        "high_adherence_rate": round(float(frame.high_adherence.mean()), 4),
        "mean_progress_score": round(float(frame.progress_score.mean()), 3),
        "age_range": [int(frame.age.min()), int(frame.age.max())],
    }
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "eda_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    frame.describe().T.to_csv(reports_dir / "descriptive_statistics.csv")
    return summary

