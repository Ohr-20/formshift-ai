# Model card

## Model system

FormShift uses two gradient-boosted tree ensembles:

1. A regressor estimates a 0–100 progress signal.
2. A classifier estimates the probability of high adherence.

At request time, the decision engine constructs 24 feasible counterfactual weeks by varying intensity, resistance-training volume, cardio volume, and exercise variety. Both models score every candidate. A transparent utility function balances predicted progress and adherence and applies an overload penalty. Exercise selection then enforces the user's location and equipment as hard constraints.

## Evaluation

The pipeline uses an 80/20 chronological split by simulated week index. Current metrics are written to `models/metrics.json` and embedded in the deployment artifact. The project reports MAE and R² for progress, plus ROC AUC and accuracy for adherence.

## Runtime

Trained scikit-learn trees are exported to compact JSON. The Vercel service reproduces tree inference with Python's standard library, keeping deployment small and deterministic.

## Limitations and safety

This is an educational planning model, not a medical device. Predictions are relative rankings over simulated candidates, not promises of physiological outcomes. The app rejects users under 18, provides stop conditions, and directs users with injuries, symptoms, pregnancy, medical conditions, or eating-disorder history to qualified professionals. Calorie and protein values are approximate planning ranges.

