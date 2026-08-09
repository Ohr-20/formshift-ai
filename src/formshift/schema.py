"""Shared feature definitions for training and deployment."""

FEATURES = [
    "age", "bmi", "experience_code", "goal_code", "days_available",
    "minutes_per_session", "home_only", "equipment_score", "sleep_hours",
    "stress", "soreness", "steps_daily", "plan_intensity", "weekly_sets",
    "cardio_minutes", "variety_score", "protein_g_per_kg",
    "calorie_strategy_code",
]

GOAL_CODES = {"fat_loss": 0, "muscle_gain": 1, "general_fitness": 2, "endurance": 3}
EXPERIENCE_CODES = {"beginner": 0, "intermediate": 1, "advanced": 2}

