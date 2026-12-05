# Decider — EG2 Decision Workbench

Local, offline-first workbench for testing on-device single-pass decision models with **MediaPipe `DecisionMaker`** and **EmbeddingGemma 2** (`embeddinggemma-2-text-270m.litertlm`, Apache 2.0).

Supports **Choice routing**, **Boolean checks**, **Rubric scoring**, **Multi-question schemas**, **Few-shot fitted heads** (`export_fitted_head`), and optional **Vision (screenshot/image + caption)** classification via `google/embeddinggemma-2`—with automatic GPU acceleration (LiteRT WebGPU/Vulkan + CUDA) and seamless **CPU-only fallback** on machines without a GPU.

## Quickstart

```bash
git clone git@github.com:Sadman007/decider.git
cd decider
./setup.sh --run

# Optional: include PyTorch + sentence-transformers for the Vision tab (screenshot paste/upload)
./setup.sh --vision --run
```

Then open **http://127.0.0.1:8000** in your browser.

`setup.sh` handles everything automatically:
1. Creates `.venv` (Python 3.10+) and installs `requirements.txt`
2. Downloads `models/embeddinggemma-2-text-270m.litertlm` (~157 MB, ungated Apache 2.0)
3. Safely probes whether MediaPipe's GPU delegate works on your machine and verifies XNNPACK CPU

## Running Manually / CPU-Only Machines

If your PC does not have a compatible GPU/Vulkan driver, `server.py` automatically detects this in an isolated subprocess probe at startup (so native driver errors never crash the server), falls back to **XNNPACK CPU**, and disables the GPU toggle in the UI.

You can also force CPU-only mode explicitly:

```bash
# Via setup.sh
./setup.sh --run --cpu

# Or directly
DECISION_DELEGATE=cpu .venv/bin/python -m uvicorn server:app --host 127.0.0.1 --port 8000
```

## Endpoints

- `GET /api/status` — active delegate, available delegates (`gpu` / `cpu`), model metadata, load timings
- `POST /api/choice` — zero-shot classification (`ChoiceQuestion`, `prewarm_choice`, `normalize_prior`, `temperature`)
- `POST /api/boolean` — yes/no condition check (`BooleanQuestion`, adjustable threshold)
- `POST /api/score` — ordered rubric grading (`ScoreQuestion`, expected score + level probabilities)
- `POST /api/schema` — evaluate boolean + choice + score together in one call (`evaluate_schema`)
- `POST /api/fewshot/fit` & `POST /api/fewshot/eval` — fit and evaluate lightweight few-shot linear heads (`export_fitted_head`)
- `POST /api/vision` — optional screenshot/image (+ optional caption) classification via lazy-loaded `google/embeddinggemma-2` (440M text+vision, requires `./setup.sh --vision`)
