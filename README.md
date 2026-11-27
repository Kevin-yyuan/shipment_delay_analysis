# Shipment delay prediction

**Predicts whether a shipment will arrive late and serves the prediction through an API, so customer service can warn customers first. On held-out shipments the models rank late shipments modestly (ROC AUC 0.65).**

[![License: MIT](https://img.shields.io/badge/license-MIT-teal.svg)](LICENSE) · [On kevinyy.com](https://www.kevinyy.com/#p-shipment-delay)

## What it shows
- **The problem:** customers hear about late deliveries after the fact.
- **The approach:** features from the plan (carrier, route, distance, transit days, pickup month and holidays), logistic regression and random forest, a FastAPI endpoint for single shipments or a CSV, and a Streamlit front end.
- **The result:** on a 20% holdout (200 shipments, 34% late), logistic regression reaches ROC AUC 0.656 and random forest 0.646. At a 0.5 cut-off the random forest is right 58% of the time it predicts late and catches 34% of late shipments.

## Run it
```bash
uv venv && uv pip install -r requirements.txt
uv run python generate_dataset.py && uv run python src/train.py
uv run uvicorn src.main:app --reload     # POST /predict or /predict_file
```
`uv run streamlit run src/app.py` opens the front end. A `Dockerfile` packages the API.

## How it works
1. `generate_dataset.py` writes 1,000 historical and 50 upcoming shipments (seeded).
2. `src/train.py` builds the features, one-hot encodes carrier, route and weekday, trains both models, reports holdout metrics against an "always on time" baseline, and saves everything to `models/`.
3. `src/predict.py` scores new shipments; `src/main.py` exposes it over FastAPI.

## Data
Synthetic. Late odds rise with distance, in December and with tight transit plans, and differ by carrier.

## Limits and next steps
- **Modest signal, small data.** 1,000 shipments over 36 routes leaves few examples per route.
- **Re-checked 2026-11-27:** the first version drew delays at random, so no model could learn them, and training crashed on a fresh clone because `models/` didn't exist. Both are fixed.

MIT licensed. By [Kevin Y](https://www.kevinyy.com/).
