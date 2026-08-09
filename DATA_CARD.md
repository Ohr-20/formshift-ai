# Data card

## Dataset

`simulated_user_weeks.csv` is a reproducible, synthetic product-development dataset generated with `numpy` from a fixed seed. It contains 12,000 hypothetical user-weeks and 24 columns. Raw observations are not collected from people and the dataset contains no personal data.

The simulator varies age, body measurements, goal, experience, time availability, training location, equipment access, sleep, stress, soreness, steps, proposed intensity, volume, cardio, exercise variety, protein strategy, and energy strategy. Targets represent a simulated adherence outcome and a 0–100 progress signal.

## Intended use

The data supports demonstration of an end-to-end ML workflow and product prototyping. It lets the application compare internally consistent candidate plans under controlled assumptions.

## Important limitations

- Synthetic associations are assumptions, not clinical evidence.
- The models cannot establish causality or predict an individual's health outcome.
- Groups outside the supported adult range are excluded.
- Body measurements are used only for BMI features and approximate energy ranges; they do not define health.
- The dataset should be replaced or recalibrated with consented, appropriately governed real-world outcomes before consequential use.

## Reproduction

Run `python scripts/run_pipeline.py`. This recreates the processed CSV, EDA outputs, trained models, evaluation metrics, and dependency-free Vercel model artifact.

