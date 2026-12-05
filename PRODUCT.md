# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Plain static HTML/CSS/JS served by a Python FastAPI + uvicorn local server running MediaPipe `DecisionMaker` (v1.3.0) in `.venv`.

## Users

Local ML / on-device AI engineer running experiments on an Ubuntu workstation with an NVIDIA RTX 3060 (12 GB) and CPU fallback, interactively testing single-pass on-device decision models.

## Product Purpose

Provide a local, low-latency interactive workbench to test, inspect, and compare MediaPipe `DecisionMaker` capabilities powered by EmbeddingGemma 2 (`embeddinggemma-2-text-270m.litertlm`), exposing calibrated probabilities, confidence scores, expected rubric scores, few-shot fitted heads, and live GPU vs. CPU delegate latency on localhost.

## Positioning

True zero-decoding, single-forward-pass on-device decision inference via LiteRT WebGPU/Vulkan (RTX 3060) and XNNPACK CPU—no cloud calls, no token streaming, no JSON parsing brittleness, with live visibility into prewarm/eval timing and delegate switching.

## Operating Context

Used locally in a desktop browser (`http://127.0.0.1:8000`) during hands-on ML prototyping and evaluation sessions: editing candidate criteria, pasting test inputs, tuning thresholds/temperature/`normalize_prior`, fitting lightweight few-shot heads in-browser, and comparing GPU vs. CPU execution speed.

## Capabilities and Constraints

- **Model:** `models/embeddinggemma-2-text-270m.litertlm` (157 MB, Apache 2.0, text 270M bi-encoder).
- **Delegates:** Live switcher between `GPU` (LiteRT WebGPU/Vulkan, RTX 3060, ~15.5 ms warm eval) and `CPU` (XNNPACK, ~23.8 ms warm eval), with real prewarm and eval millisecond readouts.
- **Decision modes:**
  1. `BooleanQuestion` — condition, threshold, temperature, `normalize_prior`, returns `value`, `probability_true`, `confidence`.
  2. `ChoiceQuestion` — key-to-description criteria map, temperature, `normalize_prior`, returns `selected_key`, full `probabilities` distribution, `confidence`, `prediction_set`.
  3. `ScoreQuestion` — ordered rubric levels, temperature, returns `expected_score`, per-level `probabilities`, `confidence`.
  4. `evaluate_schema` — run multiple typed questions (boolean + choice + score) together over one shared input with `prewarm_schema`.
  5. Few-Shot (`ChoiceQuestion` with `examples` + `export_fitted_head`) — fit an on-the-fly linear classifier head over EG2 embeddings, inspect its byte size, and evaluate arbitrary inputs against the fitted head.
- **Constraints:** 100% local, zero telemetry, zero external API calls, fast single-process Python server with thread-safe `DecisionMaker` execution.

## Brand Commitments

- User explicitly requested a **simple, retro style UI**.
- **Strict restraint:** UI must stay genuinely simple and bloat-free (no decorative clutter, no nested cards, no unnecessary controls).

## Evidence on Hand

- Verified working local setup in `.venv` (`mediapipe 1.3.0`, Python 3.14.4).
- Verified model file at `models/embeddinggemma-2-text-270m.litertlm`.
- Verified baseline CLI demo at `demo_eg2_decision.py`.
- Measured baseline latencies on this PC: GPU load ~2.5 s / prewarm ~99 ms / eval ~15.5 ms; CPU load ~201 ms / prewarm ~173 ms / eval ~23.8 ms.

## Product Principles

- Immediate experimentation: every mode ships with realistic, one-click editable presets so the user gets live calibrated probabilities on first click.
- Radical transparency: always show exact probabilities, confidence, delegate (GPU/CPU), prewarm vs. eval latency in ms, and fitted-head size in bytes.
- Operational restraint: keep controls crisp, keyboard-friendly, and scannable—retro character without obscuring the workbench task.
