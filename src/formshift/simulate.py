"""Generate reproducible longitudinal user-week data for model development.

The simulator is explicit about its assumptions. It is a product-development
dataset, not clinical evidence, and is documented in DATA_CARD.md.
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from .schema import FEATURES


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def simulate_user_weeks(n_rows: int = 12000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 66, n_rows)
    height = np.clip(rng.normal(171, 10, n_rows), 145, 202)
    weight = np.clip(rng.normal(76, 17, n_rows), 43, 145)
    bmi = np.clip(weight / (height / 100) ** 2, 17, 42)
    experience = rng.choice([0, 1, 2], n_rows, p=[0.48, 0.36, 0.16])
    goal = rng.choice([0, 1, 2, 3], n_rows, p=[0.31, 0.29, 0.27, 0.13])
    days = rng.integers(2, 7, n_rows)
    minutes = rng.choice([20, 30, 40, 45, 60, 75, 90], n_rows,
                         p=[.07, .16, .13, .20, .28, .10, .06])
    home = rng.binomial(1, .54, n_rows)
    equipment = np.where(home == 1, rng.beta(1.7, 3.2, n_rows), rng.beta(4.0, 1.5, n_rows))
    sleep = np.clip(rng.normal(7.0, 1.05, n_rows), 4.2, 9.6)
    stress = rng.integers(1, 6, n_rows)
    soreness = rng.integers(1, 6, n_rows)
    steps = np.clip(rng.normal(7200, 2900, n_rows), 1200, 18000).astype(int)
    intensity = rng.uniform(.48, .93, n_rows)
    sets = rng.integers(28, 101, n_rows)
    cardio = rng.integers(0, 221, n_rows)
    variety = rng.uniform(.25, 1.0, n_rows)
    protein = rng.uniform(.75, 2.05, n_rows)
    calorie_strategy = np.select([goal == 0, goal == 1], [-1, 1], default=0)

    readiness = np.clip((sleep - 4.2) / 5.4 * .50 + (6 - stress) / 5 * .28 +
                        (6 - soreness) / 5 * .22, 0, 1)
    ideal_intensity = .58 + .08 * experience + .10 * readiness
    intensity_mismatch = np.abs(intensity - ideal_intensity)
    ideal_sets = 38 + 16 * experience + 6 * days + 10 * (goal == 1) - 8 * (readiness < .35)
    volume_mismatch = np.abs(sets - ideal_sets) / 60
    time_pressure = np.maximum(0, (days * minutes - (150 + 45 * experience)) / 250)
    equipment_friction = home * np.maximum(0, variety - (.42 + .58 * equipment))
    recovery_debt = np.maximum(0, 7.1 - sleep) * .24 + (stress - 1) * .10 + (soreness - 1) * .09
    plan_fit = 1 - intensity_mismatch * 2.0 - volume_mismatch * .55 - equipment_friction * .70

    adherence_logit = (-.45 + 2.15 * plan_fit + .85 * readiness - 1.55 * time_pressure
                       - 1.30 * recovery_debt + .32 * variety + rng.normal(0, .58, n_rows))
    adherence_probability = _sigmoid(adherence_logit)
    high_adherence = rng.binomial(1, adherence_probability)

    goal_cardio_fit = np.where(goal == 3, np.minimum(cardio / 150, 1.2),
                               np.where(goal == 0, np.minimum(cardio / 110, 1.1), .65))
    protein_fit = np.clip((protein - .75) / .85, 0, 1)
    stimulus = np.clip(1 - intensity_mismatch * 2.4, 0, 1) * .43 + np.clip(1 - volume_mismatch, 0, 1) * .28
    progress = (10 + 49 * stimulus + 13 * readiness + 10 * goal_cardio_fit +
                8 * protein_fit + 9 * adherence_probability - 11 * recovery_debt +
                rng.normal(0, 4.4, n_rows))
    progress = np.clip(progress, 0, 100)

    frame = pd.DataFrame({
        "week_index": rng.integers(0, 104, n_rows), "age": age, "height_cm": height,
        "weight_kg": weight, "bmi": bmi, "experience_code": experience,
        "goal_code": goal, "days_available": days, "minutes_per_session": minutes,
        "home_only": home, "equipment_score": equipment, "sleep_hours": sleep,
        "stress": stress, "soreness": soreness, "steps_daily": steps,
        "plan_intensity": intensity, "weekly_sets": sets, "cardio_minutes": cardio,
        "variety_score": variety, "protein_g_per_kg": protein,
        "calorie_strategy_code": calorie_strategy,
        "adherence_probability": adherence_probability, "high_adherence": high_adherence,
        "progress_score": progress,
    })
    assert not frame[FEATURES].isna().any().any()
    return frame.sort_values("week_index").reset_index(drop=True)


def save_dataset(path: Path, n_rows: int = 12000, seed: int = 42) -> pd.DataFrame:
    frame = simulate_user_weeks(n_rows=n_rows, seed=seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return frame
