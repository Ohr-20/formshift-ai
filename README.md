# FORM//SHIFT AI

An adaptive fitness-and-nutrition decision engine that asks a more useful question than “What is the hardest plan?”: **Which feasible plan best balances progress with the probability that this person will follow it this week?**

FormShift generates 24 counterfactual training weeks, scores each with separate adherence and progress models, selects the best trade-off, explains the decision, filters exercises against the user's actual equipment, and creates recovery-aware adjustment rules plus a flexible nutrition structure.

## What makes it different

- **Counterfactual search:** 24 intensity, volume, cardio, and variety combinations are ranked per request.
- **Dual-objective ML:** gradient-boosting models separately estimate progress and follow-through.
- **Hard feasibility constraints:** home/gym/hybrid location and owned equipment control exercise eligibility.
- **Readiness adaptation:** sleep, stress, and soreness alter the recommended intensity and provide green/amber/red rules.
- **Explainability:** the winning plan includes human-readable reasons and model scores.
- **Flexible nutrition:** estimated energy and protein ranges are paired with meal architecture, not a brittle menu.

## End-to-end pipeline

```text
Synthetic longitudinal data → EDA & quality audit → chronological split
→ gradient-boosting models → evaluation → compact JSON export
→ counterfactual optimizer → equipment-constrained plan → Vercel app
```

### 1. Data collection strategy

Version 1 uses a transparent synthetic user-week simulator because no consented outcome dataset is available. It produces 12,000 reproducible observations with workload, recovery, environment, nutrition, adherence, and progress signals. See [DATA_CARD.md](DATA_CARD.md).

A production data program would collect weekly opt-in check-ins, completed-session events, perceived exertion, and outcome trends; separate identity from training data; document consent; and retrain only after bias and calibration audits.

### 2. EDA

The pipeline checks missingness, duplicates, target balance, distributions, correlations, and nonlinear recovery–intensity patterns. It saves descriptive statistics and two publication-ready figures in `reports/`.

### 3. ML

Two gradient-boosting ensembles are evaluated on a chronological holdout. The deployable artifact contains their exact tree structures, feature order, and metrics. See [MODEL_CARD.md](MODEL_CARD.md).

### 4. Deployment

The production package in `vercel/` uses only Python's standard library. Its serverless handler serves the interface and runs the exported trees without downloading heavy ML dependencies.

## Run the full pipeline

```bash
python -m venv .venv
.venv/Scripts/activate
pip install -r requirements.txt
python scripts/run_pipeline.py
pytest -q
```

## Run the production app locally

```bash
python scripts/serve.py
```

Then open `http://localhost:8000`.

## Project structure

```text
src/formshift/       data simulation, EDA, schema, training, export
scripts/             one-command pipeline and local production server
data/                generated development data (ignored by Git)
models/              sklearn artifacts and tracked evaluation metrics
reports/             EDA summary, statistics, and generated figures
vercel/api/          dependency-free inference and HTTP handler
vercel/public/       responsive product interface
tests/               model, safety, feasibility, and behavior tests
```

## Responsible use

FormShift is educational wellness software, not medical or dietetic care. It is for adults who can exercise safely. Energy estimates are approximate. Anyone with symptoms, an injury, a medical condition, pregnancy, or an eating-disorder history should seek individualized guidance from an appropriately qualified professional.

General design guardrails are informed by the [WHO physical activity guidance](https://www.who.int/initiatives/behealthy/physical-activity), the [Dietary Guidelines for Americans](https://odphp.health.gov/our-work/nutrition-physical-activity/dietary-guidelines/current-dietary-guidelines), and published evidence on protein supplementation during resistance training ([Morton et al., 2018](https://pubmed.ncbi.nlm.nih.gov/28698222/)). These sources do not validate the synthetic prediction models.

## License

MIT

