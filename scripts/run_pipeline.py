"""Run data simulation, EDA, training, evaluation, and Vercel export."""

from pathlib import Path
import json
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from formshift.simulate import save_dataset
from formshift.eda import run_eda
from formshift.train import train_models


def main() -> None:
    data_path = ROOT / "data" / "processed" / "simulated_user_weeks.csv"
    frame = save_dataset(data_path)
    eda = run_eda(frame, ROOT / "reports")
    export_path = ROOT / "vercel" / "api" / "model.json"
    metrics = train_models(frame, ROOT / "models", export_path)
    shutil.copy2(ROOT / "models" / "metrics.json", ROOT / "vercel" / "api" / "metrics.json")
    print(json.dumps({"eda": eda, "model": metrics}, indent=2))


if __name__ == "__main__":
    main()

