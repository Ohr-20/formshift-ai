import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vercel"))

from api.index import ValidationError, create_plan


def sample_payload(**overrides):
    payload = {
        "name": "Sam", "age": 31, "height_cm": 173, "weight_kg": 74,
        "sex": "neutral", "goal": "general_fitness", "experience": "intermediate",
        "location": "home", "days": 4, "minutes": 45, "sleep": 7.1,
        "stress": 3, "soreness": 2, "steps": 7600, "equipment": ["bands", "dumbbells"],
        "diet": "mediterranean", "meals": 3, "allergies": "None",
        "adult_confirmation": True,
    }
    payload.update(overrides)
    return payload


def test_plan_is_complete_and_ranked():
    plan = create_plan(sample_payload())
    assert plan["decision"]["candidate_count"] == 24
    assert 0 <= plan["decision"]["adherence_probability"] <= 100
    assert len(plan["sessions"]) == 4
    assert len(plan["nutrition"]["meals"]) == 3


def test_bodyweight_plan_uses_no_unowned_equipment():
    plan = create_plan(sample_payload(equipment=[], days=3))
    forbidden = {"Dumbbell", "Kettlebell", "Barbell", "Cable", "Treadmill", "bike", "Band", "Pull-up"}
    names = [exercise["name"] for session in plan["sessions"] for exercise in session["exercises"]]
    assert not any(token.lower() in name.lower() for token in forbidden for name in names)


def test_low_recovery_reduces_intensity():
    low = create_plan(sample_payload(sleep=4.5, stress=5, soreness=5))
    high = create_plan(sample_payload(sleep=9, stress=1, soreness=1))
    assert low["readiness"] < high["readiness"]
    assert low["decision"]["intensity"] < high["decision"]["intensity"]


def test_underage_profile_is_rejected():
    try:
        create_plan(sample_payload(age=17))
    except ValidationError as exc:
        assert "between 18" in str(exc)
    else:
        raise AssertionError("Underage profile should be rejected")


def test_model_artifact_is_compact_and_documented():
    path = ROOT / "vercel" / "api" / "model.json"
    artifact = json.loads(path.read_text(encoding="utf-8"))
    assert artifact["version"] == "1.0.0"
    assert artifact["metrics"]["progress_r2"] > .45
    assert path.stat().st_size < 1_500_000


def test_vercel_routes_plan_and_health_to_function():
    config = json.loads((ROOT / "vercel" / "vercel.json").read_text(encoding="utf-8"))
    routes = {(item["source"], item["destination"]) for item in config["rewrites"]}
    assert ("/api/plan", "/api/index") in routes
    assert ("/api/health", "/api/index") in routes
