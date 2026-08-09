"""Dependency-free Vercel application and counterfactual planning engine."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse
import json
import math
import mimetypes

HERE = Path(__file__).resolve().parent
PUBLIC = HERE.parent / "public"

GOALS = {"fat_loss": 0, "muscle_gain": 1, "general_fitness": 2, "endurance": 3}
EXPERIENCE = {"beginner": 0, "intermediate": 1, "advanced": 2}
VALID_GOALS = set(GOALS)
VALID_EXPERIENCE = set(EXPERIENCE)
VALID_DIETS = {"omnivore", "mediterranean", "vegetarian", "vegan"}

EQUIPMENT_WEIGHTS = {
    "mat": .05, "bands": .10, "dumbbells": .18, "kettlebell": .14,
    "pullup_bar": .10, "bench": .09, "barbell": .18, "squat_rack": .18,
    "cable_machine": .14, "treadmill": .10, "stationary_bike": .10,
    "jump_rope": .05,
}

EXERCISES = [
    ("Squat to chair", "squat", (), "beginner"),
    ("Tempo bodyweight squat", "squat", (), "intermediate"),
    ("Reverse lunge", "squat", (), "beginner"),
    ("Split squat", "squat", (), "intermediate"),
    ("Goblet squat", "squat", ("dumbbells|kettlebell",), "beginner"),
    ("Barbell back squat", "squat", ("barbell", "squat_rack"), "intermediate"),
    ("Glute bridge", "hinge", ("mat?",), "beginner"),
    ("Single-leg hip bridge", "hinge", ("mat?",), "intermediate"),
    ("Dumbbell Romanian deadlift", "hinge", ("dumbbells",), "beginner"),
    ("Kettlebell deadlift", "hinge", ("kettlebell",), "beginner"),
    ("Barbell Romanian deadlift", "hinge", ("barbell",), "intermediate"),
    ("Incline push-up", "push", (), "beginner"),
    ("Push-up", "push", (), "intermediate"),
    ("Pike push-up", "push", (), "advanced"),
    ("Dumbbell floor press", "push", ("dumbbells",), "beginner"),
    ("Dumbbell overhead press", "push", ("dumbbells",), "intermediate"),
    ("Barbell bench press", "push", ("barbell", "bench"), "intermediate"),
    ("Band row", "pull", ("bands",), "beginner"),
    ("One-arm dumbbell row", "pull", ("dumbbells",), "beginner"),
    ("Pull-up progression", "pull", ("pullup_bar",), "intermediate"),
    ("Cable row", "pull", ("cable_machine",), "beginner"),
    ("Prone Y-T-W", "pull", ("mat?",), "beginner"),
    ("Dead bug", "core", ("mat?",), "beginner"),
    ("Front plank", "core", ("mat?",), "beginner"),
    ("Side plank", "core", ("mat?",), "intermediate"),
    ("Suitcase carry", "core", ("dumbbells|kettlebell",), "beginner"),
    ("Band Pallof press", "core", ("bands",), "beginner"),
    ("Marching in place", "conditioning", (), "beginner"),
    ("Low-impact shadow boxing", "conditioning", (), "beginner"),
    ("Jump-rope intervals", "conditioning", ("jump_rope",), "intermediate"),
    ("Treadmill incline walk", "conditioning", ("treadmill",), "beginner"),
    ("Stationary bike intervals", "conditioning", ("stationary_bike",), "beginner"),
    ("Kettlebell swing", "conditioning", ("kettlebell",), "intermediate"),
]

MEALS = {
    "omnivore": [
        ("Greek yogurt power bowl", "Greek yogurt, oats, berries, seeds"),
        ("Chicken grain plate", "Chicken, rice or quinoa, roasted vegetables, tahini"),
        ("Egg & vegetable wrap", "Eggs, whole-grain wrap, greens, tomato"),
        ("Salmon recovery bowl", "Salmon, potatoes, greens, olive oil and lemon"),
    ],
    "mediterranean": [
        ("Labneh mezze bowl", "Labneh, cucumber, tomato, olives, whole-grain pita"),
        ("Lentil chicken tabbouleh", "Lentils, chicken, herbs, bulgur, lemon"),
        ("Tuna bean salad", "Tuna, white beans, arugula, tomatoes, olive oil"),
        ("Herbed fish tray", "White fish, potatoes, peppers, yogurt-herb sauce"),
    ],
    "vegetarian": [
        ("Skyr oat bowl", "Skyr or Greek yogurt, oats, fruit, walnuts"),
        ("Lentil feta grain bowl", "Lentils, feta, quinoa, cucumber, greens"),
        ("Tofu vegetable stir-fry", "Tofu, mixed vegetables, rice, sesame"),
        ("Egg shakshuka plate", "Eggs, tomato-pepper sauce, beans, whole-grain bread"),
    ],
    "vegan": [
        ("Soy yogurt crunch bowl", "Fortified soy yogurt, oats, fruit, chia"),
        ("Tempeh grain bowl", "Tempeh, quinoa, greens, roasted vegetables"),
        ("Red lentil pasta", "Lentil pasta, tomato sauce, mushrooms, spinach"),
        ("Chickpea tahini wrap", "Chickpeas, tahini, vegetables, whole-grain wrap"),
    ],
}


class ValidationError(ValueError):
    pass


def _load_model() -> dict:
    path = HERE / "model.json"
    if not path.exists():
        raise RuntimeError("Model artifact is missing. Run scripts/run_pipeline.py.")
    return json.loads(path.read_text(encoding="utf-8"))


def _tree_predict(tree: dict, row: list[float]) -> float:
    node = 0
    while tree["left"][node] != -1:
        node = tree["left"][node] if row[tree["feature"][node]] <= tree["threshold"][node] else tree["right"][node]
    return tree["value"][node]


def _ensemble_predict(spec: dict, row: list[float], probability: bool = False) -> float:
    raw = spec["base"] + spec["learning_rate"] * sum(_tree_predict(t, row) for t in spec["trees"])
    return 1 / (1 + math.exp(-max(-30, min(30, raw)))) if probability else raw


def _number(data: dict, name: str, low: float, high: float) -> float:
    try:
        value = float(data[name])
    except (KeyError, TypeError, ValueError):
        raise ValidationError(f"{name.replace('_', ' ').title()} must be a number.")
    if not low <= value <= high:
        raise ValidationError(f"{name.replace('_', ' ').title()} must be between {low:g} and {high:g}.")
    return value


def validate(data: dict) -> dict:
    goal = str(data.get("goal", ""))
    experience = str(data.get("experience", ""))
    diet = str(data.get("diet", ""))
    location = str(data.get("location", ""))
    sex = str(data.get("sex", ""))
    if goal not in VALID_GOALS or experience not in VALID_EXPERIENCE:
        raise ValidationError("Choose a valid goal and experience level.")
    if diet not in VALID_DIETS or location not in {"home", "gym", "hybrid"}:
        raise ValidationError("Choose a valid diet style and training location.")
    if sex not in {"female", "male", "neutral"}:
        raise ValidationError("Choose a valid energy-estimate option.")
    equipment = data.get("equipment", [])
    if not isinstance(equipment, list):
        raise ValidationError("Equipment must be a list.")
    equipment = [x for x in equipment if x in EQUIPMENT_WEIGHTS]
    profile = {
        "name": str(data.get("name", "Athlete"))[:40].strip() or "Athlete",
        "goal": goal, "experience": experience, "diet": diet,
        "location": location, "sex": sex, "equipment": equipment,
        "allergies": str(data.get("allergies", "None stated"))[:140].strip() or "None stated",
        "age": _number(data, "age", 18, 75), "height_cm": _number(data, "height_cm", 140, 215),
        "weight_kg": _number(data, "weight_kg", 40, 180),
        "days": int(_number(data, "days", 2, 6)), "minutes": int(_number(data, "minutes", 20, 90)),
        "sleep": _number(data, "sleep", 4, 10), "stress": _number(data, "stress", 1, 5),
        "soreness": _number(data, "soreness", 1, 5), "steps": _number(data, "steps", 1000, 25000),
        "meals": int(_number(data, "meals", 2, 5)),
    }
    if not bool(data.get("adult_confirmation")):
        raise ValidationError("Confirm that you are an adult and can exercise safely.")
    return profile


def readiness(profile: dict) -> float:
    value = ((profile["sleep"] - 4) / 6 * .50 + (6 - profile["stress"]) / 5 * .28 +
             (6 - profile["soreness"]) / 5 * .22)
    return round(max(0, min(1, value)) * 100, 1)


def _equipment_score(equipment: list[str], location: str) -> float:
    base = sum(EQUIPMENT_WEIGHTS.get(item, 0) for item in equipment)
    if location == "gym":
        base = max(base, .75)
    elif location == "hybrid":
        base = max(base, .45)
    return min(1, base)


def _candidates(profile: dict, ready: float) -> list[dict]:
    exp = EXPERIENCE[profile["experience"]]
    goal = profile["goal"]
    center_intensity = .56 + .07 * exp + .12 * ready
    center_sets = 36 + 14 * exp + 6 * profile["days"] + (8 if goal == "muscle_gain" else 0)
    cardio_center = {"fat_loss": 105, "muscle_gain": 55, "general_fitness": 85, "endurance": 145}[goal]
    calorie = -1 if goal == "fat_loss" else 1 if goal == "muscle_gain" else 0
    protein = {"fat_loss": 1.55, "muscle_gain": 1.6, "general_fitness": 1.35, "endurance": 1.4}[goal]
    # Recovery is a safety constraint, not merely another optimization feature.
    intensity_ceiling = .63 if ready < .35 else .76 if ready < .55 else .92
    results = []
    for intensity_delta in (-.09, -.03, .03, .09):
        for volume_factor in (.82, 1.0, 1.16):
            for cardio_factor in (.78, 1.08):
                results.append({
                    "plan_intensity": max(.45, min(intensity_ceiling, center_intensity + intensity_delta)),
                    "weekly_sets": int(max(26, min(102, center_sets * volume_factor))),
                    "cardio_minutes": int(max(0, min(220, cardio_center * cardio_factor))),
                    "variety_score": max(.30, min(.98, .48 + _equipment_score(profile["equipment"], profile["location"]) * .42 + (volume_factor - .8) * .18)),
                    "protein_g_per_kg": protein, "calorie_strategy_code": calorie,
                })
    return results


def _feature_row(profile: dict, candidate: dict) -> list[float]:
    bmi = profile["weight_kg"] / (profile["height_cm"] / 100) ** 2
    values = {
        "age": profile["age"], "bmi": bmi, "experience_code": EXPERIENCE[profile["experience"]],
        "goal_code": GOALS[profile["goal"]], "days_available": profile["days"],
        "minutes_per_session": profile["minutes"], "home_only": int(profile["location"] == "home"),
        "equipment_score": _equipment_score(profile["equipment"], profile["location"]),
        "sleep_hours": profile["sleep"], "stress": profile["stress"], "soreness": profile["soreness"],
        "steps_daily": profile["steps"], **candidate,
    }
    return [float(values[name]) for name in MODEL["features"]]


def _available(exercise: tuple, owned: set[str]) -> bool:
    for req in exercise[2]:
        if req.endswith("?"):
            continue
        if "|" in req:
            if not any(part in owned for part in req.split("|")):
                return False
        elif req not in owned:
            return False
    return True


def _sessions(profile: dict, candidate: dict) -> list[dict]:
    owned = set(profile["equipment"])
    if profile["location"] == "gym":
        owned |= set(EQUIPMENT_WEIGHTS)
    available = [x for x in EXERCISES if _available(x, owned)]
    days = profile["days"]
    labels = ({2: ["Full body A", "Full body B"], 3: ["Full body A", "Full body B", "Full body C"],
               4: ["Upper A", "Lower A", "Upper B", "Lower B"],
               5: ["Push", "Pull", "Legs", "Upper", "Lower"],
               6: ["Push A", "Pull A", "Legs A", "Push B", "Pull B", "Legs B"]})[days]
    maps = {
        "Full": ["squat", "push", "pull", "hinge", "core"], "Upper": ["push", "pull", "push", "pull", "core"],
        "Lower": ["squat", "hinge", "squat", "hinge", "core"], "Push": ["push", "push", "squat", "core"],
        "Pull": ["pull", "hinge", "pull", "core"], "Legs": ["squat", "hinge", "squat", "core"],
    }
    reps = "6–10" if candidate["plan_intensity"] > .76 else "8–12" if candidate["plan_intensity"] > .62 else "10–15"
    rpe = round(5 + candidate["plan_intensity"] * 3.5, 1)
    weekly_sets = candidate["weekly_sets"]
    sets_each = max(2, min(4, round(weekly_sets / (days * 5))))
    sessions = []
    counters: dict[str, int] = {}
    for day_index, label in enumerate(labels):
        kind = next((k for k in maps if label.startswith(k)), "Full")
        exercises = []
        for pattern in maps[kind]:
            pool = [x for x in available if x[1] == pattern]
            if not pool:
                continue
            offset = counters.get(pattern, 0)
            chosen = pool[(offset + day_index) % len(pool)]
            counters[pattern] = offset + 1
            exercises.append({"name": chosen[0], "sets": sets_each, "reps": reps,
                              "effort": f"RPE {rpe:g}", "rest": "60–90 sec"})
        if profile["goal"] in {"fat_loss", "endurance"} and day_index < 2:
            pool = [x for x in available if x[1] == "conditioning"]
            if pool:
                exercises.append({"name": pool[day_index % len(pool)][0], "sets": 1,
                                  "reps": "8–12 min", "effort": "conversational pace", "rest": "as needed"})
        sessions.append({"day": day_index + 1, "title": label, "minutes": profile["minutes"], "exercises": exercises})
    return sessions


def _nutrition(profile: dict, candidate: dict) -> dict:
    w, h, age = profile["weight_kg"], profile["height_cm"], profile["age"]
    sex_offset = 5 if profile["sex"] == "male" else -161 if profile["sex"] == "female" else -78
    bmr = 10 * w + 6.25 * h - 5 * age + sex_offset
    activity = 1.28 + min(.22, profile["steps"] / 70000) + min(.15, profile["days"] * .022)
    maintenance = bmr * activity
    multiplier = {-1: .88, 0: 1.0, 1: 1.10}[candidate["calorie_strategy_code"]]
    center = max(1300, maintenance * multiplier)
    protein = candidate["protein_g_per_kg"] * w
    meal_bank = MEALS[profile["diet"]]
    meals = []
    for i in range(profile["meals"]):
        name, contents = meal_bank[i % len(meal_bank)]
        meals.append({"name": name, "contents": contents})
    return {
        "energy_range": [int(round((center - 100) / 10) * 10), int(round((center + 100) / 10) * 10)],
        "protein_range": [int(round(protein * .9)), int(round(protein * 1.1))],
        "meals": meals, "diet": profile["diet"].replace("_", " ").title(),
        "allergy_note": profile["allergies"],
        "principles": ["Build each meal around a protein source", "Use mostly minimally processed foods",
                       "Place a carbohydrate-rich meal near harder sessions", "Adjust portions using 2-week weight and energy trends"],
    }


def create_plan(payload: dict) -> dict:
    profile = validate(payload)
    ready = readiness(profile) / 100
    ranked = []
    for candidate in _candidates(profile, ready):
        row = _feature_row(profile, candidate)
        progress = max(0, min(100, _ensemble_predict(MODEL["progress"], row)))
        adherence = _ensemble_predict(MODEL["adherence"], row, True)
        overload_penalty = max(0, candidate["weekly_sets"] - (40 + 16 * EXPERIENCE[profile["experience"]] + profile["days"] * 6)) * .15
        utility = progress * .56 + adherence * 44 - overload_penalty
        ranked.append((utility, progress, adherence, candidate))
    ranked.sort(key=lambda x: x[0], reverse=True)
    best, alternative = ranked[0], ranked[1]
    candidate = best[3]
    intensity_label = "deload-biased" if candidate["plan_intensity"] < .62 else "balanced" if candidate["plan_intensity"] < .76 else "performance-biased"
    reasons = [
        f"It scored {best[2] * 100:.0f}% for likely adherence across 24 counterfactual weeks.",
        f"Your recovery signal is {ready * 100:.0f}/100, so intensity is {intensity_label}.",
        f"Every exercise is feasible for {profile['location']} training with your selected equipment.",
    ]
    return {
        "profile": {"name": profile["name"], "goal": profile["goal"].replace("_", " ").title(),
                    "location": profile["location"].title(), "experience": profile["experience"].title()},
        "readiness": round(ready * 100), "readiness_label": "ready to push" if ready >= .72 else "steady build" if ready >= .48 else "recovery first",
        "decision": {"candidate_count": len(ranked), "predicted_progress": round(best[1], 1),
                     "adherence_probability": round(best[2] * 100), "weekly_sets": candidate["weekly_sets"],
                     "cardio_minutes": candidate["cardio_minutes"], "intensity": round(candidate["plan_intensity"] * 100),
                     "alternative_delta": round((best[0] - alternative[0]), 1), "reasons": reasons},
        "sessions": _sessions(profile, candidate), "nutrition": _nutrition(profile, candidate),
        "adaptation": {
            "green": "Follow the prescription and add 1–2 reps when all sets feel below target effort.",
            "amber": "If sleep drops below 6 hours or soreness reaches 4/5, remove one set from each exercise.",
            "red": "If pain, illness, dizziness, or unusual symptoms appear, stop and seek qualified advice.",
        },
        "disclaimer": "Educational planning only—not medical or dietetic care. Energy is an estimate. Consult a qualified professional for medical conditions, pregnancy, eating-disorder history, injuries, or symptoms.",
        "model": MODEL.get("metrics", {}),
    }


try:
    MODEL = _load_model()
except RuntimeError:
    MODEL = {"features": [], "progress": {}, "adherence": {}, "metrics": {}}


class handler(BaseHTTPRequestHandler):
    def _send_json(self, status: int, value: dict) -> None:
        body = json.dumps(value).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        if urlparse(self.path).path not in {"/api/plan", "/api/index"}:
            self._send_json(404, {"error": "Not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 40_000:
                raise ValidationError("Request is too large.")
            payload = json.loads(self.rfile.read(length) or b"{}")
            self._send_json(200, create_plan(payload))
        except ValidationError as exc:
            self._send_json(400, {"error": str(exc)})
        except (json.JSONDecodeError, TypeError):
            self._send_json(400, {"error": "Invalid request."})
        except Exception:
            self._send_json(500, {"error": "The planning engine could not complete this request."})

    def do_GET(self) -> None:
        route = urlparse(self.path).path
        if route in {"/api/health", "/api/index"}:
            self._send_json(200, {"status": "ok", "model_version": MODEL.get("version")})
            return
        files = {"/": "index.html", "/index.html": "index.html", "/styles.css": "styles.css", "/app.js": "app.js"}
        filename = files.get(route)
        if not filename:
            self.send_error(404)
            return
        body = (PUBLIC / filename).read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(filename)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "public, max-age=300")
        self.end_headers()
        self.wfile.write(body)
