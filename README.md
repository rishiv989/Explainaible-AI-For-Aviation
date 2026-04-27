# AeroXAI

AeroXAI is a causal explainable aircraft failure diagnosis and adaptive decision support platform built around the NASA C-MAPSS dataset. The project follows the architecture in the planning PDF: data ingestion, feature engineering, dual-output diagnosis modeling, explainability, counterfactual reasoning, causal propagation, decision support, and role-adaptive explanations.

The primary training and inference path now uses PyTorch and will automatically use CUDA when a compatible GPU is available.

## What is included

- `src/`: core Python modules for each architecture layer
- `api/`: FastAPI endpoints for prediction, explanation, counterfactuals, propagation, and audit trails
- `web/`: a custom HTML dashboard shell for the command center
- `data/`: expected location for raw and processed C-MAPSS files
- `results/`: plots and generated audit trail artifacts

## Expected dataset layout

Download the NASA C-MAPSS FD002 dataset and place the raw files under:

- `data/raw/CMaps/train_FD002.txt`
- `data/raw/CMaps/test_FD002.txt`
- `data/raw/CMaps/RUL_FD002.txt`

The loader also works with any other C-MAPSS split that follows the same text-file format.

## Quick start

```bash
python -m pip install -r requirements.txt
python scripts/preprocess_fd002.py
python scripts/train_fd002.py
uvicorn api.main:app --reload
```

Then open `http://127.0.0.1:8000/frontend/` in a browser.

## Suggested workflow

1. Add the C-MAPSS raw files to `data/raw/`.
2. Run `python scripts/preprocess_fd002.py` to prepare and persist FD002 arrays.
3. Run `python scripts/train_fd002.py` to train and save the dual-output PyTorch LSTM.
4. Run `python scripts/generate_fd002_outputs.py` to produce SHAP, attention, propagation, and audit artifacts.
5. Serve outputs through the API and visualize them in the dashboard.

## Environment

If you want live role-adaptive explanations or engine chat from an LLM, set one of these:

- `OPENROUTER_API_KEY` to enable OpenRouter
- `OPENROUTER_MODEL=openai/gpt-oss-120b:free` to use the free `gpt-oss-120b` route
- optional `OPENROUTER_SITE_URL` and `OPENROUTER_APP_NAME` for OpenRouter headers

If you prefer direct OpenAI instead, set `OPENAI_API_KEY` and optionally `OPENAI_MODEL`.
