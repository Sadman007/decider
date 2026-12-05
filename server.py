"""Local FastAPI service for MediaPipe DecisionMaker + EmbeddingGemma 2 (dual GPU + CPU)."""

from __future__ import annotations

import base64
import importlib.util
import io
import math
import os
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple

import numpy as np

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from mediapipe.tasks.python import BaseOptions, decision
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"
MODEL_PATH = BASE_DIR / "models" / "embeddinggemma-2-text-270m.litertlm"
DelegateName = Literal["gpu", "cpu"]


def detect_gpu_name() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2,
        ).strip()
        if out:
            return out.splitlines()[0].strip()
    except Exception:
        pass
    return None


def probe_gpu_delegate(model_path: Path) -> tuple[bool, Optional[str]]:
    """Probe MediaPipe GPU delegate in an isolated child process.

    Prevents broken/missing Vulkan or WebGPU drivers on CPU-only machines from
    crashing the main server process via native abort/segfault.
    """
    code = (
        "from mediapipe.tasks.python import BaseOptions, decision; "
        f"opts = decision.DecisionMakerOptions(base_options=BaseOptions("
        f"model_asset_path={str(model_path)!r}, delegate=BaseOptions.Delegate.GPU)); "
        "dm = decision.DecisionMaker.create_from_options(opts); dm.close()"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            text=True,
            timeout=20,
        )
        if proc.returncode == 0:
            return True, None
        err_tail = (proc.stderr or "").strip().splitlines()[-1:] or [f"exit code {proc.returncode}"]
        return False, err_tail[0]
    except Exception as exc:
        return False, str(exc)


class FittedHeadEntry(BaseModel):
    head_id: str
    classes: List[str]
    size_bytes: int
    fit_ms: float
    delegate: str
    raw_bytes: bytes = Field(exclude=True)


class DecisionService:
    """Thread-safe dual-delegate (GPU + CPU) MediaPipe DecisionMaker holder.

    Keeping both engines alive makes GPU <-> CPU switching instantaneous and
    prevents multi-tab delegate desync because every call specifies its delegate.
    """

    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path
        self.gpu_name = detect_gpu_name()
        self._lock = threading.Lock()
        self._engines: Dict[DelegateName, decision.DecisionMaker] = {}
        self._load_ms: Dict[DelegateName, float] = {}
        self.gpu_error: Optional[str] = None
        self.default_delegate: DelegateName = "gpu"
        self._fitted_heads: Dict[str, FittedHeadEntry] = {}

        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file missing: {self.model_path}")

        pref = os.environ.get("DECISION_DELEGATE", "auto").strip().lower()
        if pref == "cpu":
            self.gpu_error = "Disabled via DECISION_DELEGATE=cpu"
            self.default_delegate = "cpu"
        else:
            gpu_ok, probe_err = probe_gpu_delegate(self.model_path)
            if gpu_ok:
                try:
                    self._init_engine_unlocked("gpu")
                except Exception as exc:
                    self.gpu_error = str(exc)
                    self.default_delegate = "cpu"
            else:
                self.gpu_error = probe_err or "No compatible GPU/Vulkan delegate detected"
                self.default_delegate = "cpu"

        self._init_engine_unlocked("cpu")

    def _init_engine_unlocked(self, target: DelegateName) -> decision.DecisionMaker:
        if target in self._engines:
            return self._engines[target]
        mp_delegate = (
            BaseOptions.Delegate.GPU if target == "gpu" else BaseOptions.Delegate.CPU
        )
        t0 = time.perf_counter()
        opts = decision.DecisionMakerOptions(
            base_options=BaseOptions(
                model_asset_path=str(self.model_path),
                delegate=mp_delegate,
            )
        )
        dm = decision.DecisionMaker.create_from_options(opts)
        self._engines[target] = dm
        self._load_ms[target] = round((time.perf_counter() - t0) * 1000.0, 1)
        return dm

    def _get_engine_unlocked(self, requested: Optional[DelegateName]) -> tuple[DelegateName, decision.DecisionMaker]:
        target: DelegateName = requested or self.default_delegate
        if target not in self._engines:
            if target == "gpu":
                raise HTTPException(
                    status_code=503,
                    detail=f"GPU delegate unavailable: {self.gpu_error or 'not initialized'}",
                )
            self._init_engine_unlocked(target)
        return target, self._engines[target]

    def _backend_label(self, target: DelegateName) -> str:
        if target == "gpu":
            return f"LiteRT WebGPU · {self.gpu_name}" if self.gpu_name else "LiteRT WebGPU · GPU"
        return "LiteRT XNNPACK · CPU"

    def status(self, requested: Optional[DelegateName] = None) -> dict:
        with self._lock:
            active: DelegateName = requested if (requested and requested in self._engines) else self.default_delegate
            size_mb = round(self.model_path.stat().st_size / (1024 * 1024), 1)
            gpu_available = "gpu" in self._engines
            return {
                "delegate": active,
                "gpu_available": gpu_available,
                "available_delegates": list(self._engines.keys()),
                "backend_label": self._backend_label(active),
                "gpu_name": self.gpu_name if gpu_available else None,
                "model_name": self.model_path.name,
                "model_size_mb": size_mb,
                "load_ms": self._load_ms.get(active, 0.0),
                "load_ms_by_delegate": dict(self._load_ms),
                "gpu_reason": self.gpu_error if not gpu_available else None,
            }

    def select_delegate(self, target: DelegateName) -> dict:
        with self._lock:
            self._get_engine_unlocked(target)
        return self.status(target)

    def run_choice(self, req: "ChoiceRequest") -> dict:
        criteria = {k.strip(): v.strip() for k, v in req.criteria.items() if k.strip() and v.strip()}
        if len(criteria) < 2:
            raise HTTPException(status_code=422, detail="Provide at least 2 non-empty choice criteria.")

        q = decision.ChoiceQuestion(
            criteria=criteria,
            normalize_prior=req.normalize_prior,
            temperature=req.temperature,
        )
        with self._lock:
            active, dm = self._get_engine_unlocked(req.delegate)
            if req.prewarm_only:
                t0 = time.perf_counter()
                dm.prewarm_choice(q)
                prewarm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return {
                    "prewarm_only": True,
                    "prewarm_ms": prewarm_ms,
                    "delegate": active,
                    "backend_label": self._backend_label(active),
                    "classes": list(criteria.keys()),
                }

            if not req.text.strip():
                raise HTTPException(status_code=422, detail="Input text cannot be empty.")

            t0 = time.perf_counter()
            res = dm.evaluate_choice(req.text, q)
            eval_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            sorted_probs = dict(
                sorted(res.probabilities.items(), key=lambda kv: kv[1], reverse=True)
            )
            return {
                "selected_key": res.selected_key,
                "probabilities": {k: round(float(v), 5) for k, v in sorted_probs.items()},
                "confidence": round(float(res.confidence), 5),
                "prediction_set": list(res.prediction_set),
                "eval_ms": eval_ms,
                "delegate": active,
                "backend_label": self._backend_label(active),
            }

    def run_boolean(self, req: "BooleanRequest") -> dict:
        if not req.condition.strip():
            raise HTTPException(status_code=422, detail="Boolean condition cannot be empty.")

        q = decision.BooleanQuestion(
            condition=req.condition.strip(),
            threshold=req.threshold,
            normalize_prior=req.normalize_prior,
            temperature=req.temperature,
        )
        with self._lock:
            active, dm = self._get_engine_unlocked(req.delegate)
            if req.prewarm_only:
                t0 = time.perf_counter()
                dm.prewarm_boolean(q)
                prewarm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return {
                    "prewarm_only": True,
                    "prewarm_ms": prewarm_ms,
                    "delegate": active,
                    "backend_label": self._backend_label(active),
                }

            if not req.text.strip():
                raise HTTPException(status_code=422, detail="Input text cannot be empty.")

            t0 = time.perf_counter()
            res = dm.evaluate_boolean(req.text, q)
            eval_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "value": bool(res.value),
                "probability_true": round(float(res.probability_true), 5),
                "confidence": round(float(res.confidence), 5),
                "threshold": req.threshold,
                "eval_ms": eval_ms,
                "delegate": active,
                "backend_label": self._backend_label(active),
            }

    def run_score(self, req: "ScoreRequest") -> dict:
        rubric = [item.strip() for item in req.rubric if item.strip()]
        if len(rubric) < 2:
            raise HTTPException(status_code=422, detail="Provide at least 2 ordered rubric levels.")
        if not req.text.strip():
            raise HTTPException(status_code=422, detail="Input text cannot be empty.")

        q = decision.ScoreQuestion(rubric=rubric, temperature=req.temperature)
        with self._lock:
            active, dm = self._get_engine_unlocked(req.delegate)
            t0 = time.perf_counter()
            res = dm.evaluate_score(req.text, q)
            eval_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return {
                "expected_score": round(float(res.expected_score), 4),
                "max_score": len(rubric) - 1,
                "probabilities": [round(float(p), 5) for p in res.probabilities],
                "rubric": rubric,
                "confidence": round(float(res.confidence), 5),
                "selected_key": str(res.selected_key),
                "eval_ms": eval_ms,
                "delegate": active,
                "backend_label": self._backend_label(active),
            }

    def run_schema(self, req: "SchemaRequest") -> dict:
        questions: Dict[str, object] = {}
        if req.boolean_condition and req.boolean_condition.strip():
            questions["boolean"] = decision.BooleanQuestion(
                condition=req.boolean_condition.strip(),
                threshold=req.boolean_threshold,
                normalize_prior=req.normalize_prior,
            )
        clean_criteria = {
            k.strip(): v.strip()
            for k, v in req.choice_criteria.items()
            if k.strip() and v.strip()
        }
        if len(clean_criteria) >= 2:
            questions["choice"] = decision.ChoiceQuestion(
                criteria=clean_criteria,
                normalize_prior=req.normalize_prior,
            )
        clean_rubric = [r.strip() for r in req.score_rubric if r.strip()]
        if len(clean_rubric) >= 2:
            questions["score"] = decision.ScoreQuestion(rubric=clean_rubric)

        if not questions:
            raise HTTPException(
                status_code=422,
                detail="Configure at least one valid question in the schema.",
            )

        with self._lock:
            active, dm = self._get_engine_unlocked(req.delegate)
            if req.prewarm_only:
                t0 = time.perf_counter()
                dm.prewarm_schema(questions)
                prewarm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return {
                    "prewarm_only": True,
                    "prewarm_ms": prewarm_ms,
                    "delegate": active,
                    "backend_label": self._backend_label(active),
                    "question_keys": list(questions.keys()),
                }

            if not req.text.strip():
                raise HTTPException(status_code=422, detail="Input text cannot be empty.")

            t0 = time.perf_counter()
            raw = dm.evaluate_schema(req.text, questions)
            eval_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            out: dict = {
                "eval_ms": eval_ms,
                "delegate": active,
                "backend_label": self._backend_label(active),
                "results": {},
            }
            if "boolean" in raw:
                b = raw["boolean"]
                out["results"]["boolean"] = {
                    "value": bool(b.value),
                    "probability_true": round(float(b.probability_true), 5),
                    "confidence": round(float(b.confidence), 5),
                    "threshold": req.boolean_threshold,
                }
            if "choice" in raw:
                c = raw["choice"]
                sorted_probs = dict(
                    sorted(c.probabilities.items(), key=lambda kv: kv[1], reverse=True)
                )
                out["results"]["choice"] = {
                    "selected_key": c.selected_key,
                    "probabilities": {k: round(float(v), 5) for k, v in sorted_probs.items()},
                    "confidence": round(float(c.confidence), 5),
                }
            if "score" in raw:
                s = raw["score"]
                out["results"]["score"] = {
                    "expected_score": round(float(s.expected_score), 4),
                    "max_score": len(clean_rubric) - 1,
                    "probabilities": [round(float(p), 5) for p in s.probabilities],
                    "rubric": clean_rubric,
                    "confidence": round(float(s.confidence), 5),
                }
            return out

    def fit_fewshot(self, req: "FewShotFitRequest") -> dict:
        clean: Dict[str, List[str]] = {}
        for k, exs in req.examples.items():
            key = k.strip()
            cleaned_exs = [e.strip() for e in exs if e.strip()]
            if key and cleaned_exs:
                clean[key] = cleaned_exs
        if len(clean) < 2:
            raise HTTPException(
                status_code=422,
                detail="Provide at least 2 classes with at least 1 example each.",
            )

        q = decision.ChoiceQuestion(
            examples=clean,
            temperature=req.temperature,
            balance_class_weights=req.balance_class_weights,
        )
        with self._lock:
            active, dm = self._get_engine_unlocked(req.delegate)
            t0 = time.perf_counter()
            head_bytes = dm.export_fitted_head(q)
            fit_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            head_id = uuid.uuid4().hex[:10]
            if len(self._fitted_heads) >= 8:
                oldest = next(iter(self._fitted_heads))
                self._fitted_heads.pop(oldest, None)
            entry = FittedHeadEntry(
                head_id=head_id,
                classes=list(clean.keys()),
                size_bytes=len(head_bytes),
                fit_ms=fit_ms,
                delegate=active,
                raw_bytes=head_bytes,
            )
            self._fitted_heads[head_id] = entry
            out = entry.model_dump()
            out["backend_label"] = self._backend_label(active)
            return out

    def eval_fewshot(self, req: "FewShotEvalRequest") -> dict:
        if not req.text.strip():
            raise HTTPException(status_code=422, detail="Input text cannot be empty.")

        head_bytes: Optional[bytes] = None
        fit_ms: Optional[float] = None
        head_id = req.head_id

        with self._lock:
            active, dm = self._get_engine_unlocked(req.delegate)
            if head_id and head_id in self._fitted_heads:
                head_bytes = self._fitted_heads[head_id].raw_bytes
            elif req.examples:
                clean = {
                    k.strip(): [e.strip() for e in exs if e.strip()]
                    for k, exs in req.examples.items()
                    if k.strip() and any(e.strip() for e in exs)
                }
                if len(clean) < 2:
                    raise HTTPException(
                        status_code=422,
                        detail="Provide at least 2 classes with at least 1 example each.",
                    )
                t_fit = time.perf_counter()
                head_bytes = dm.export_fitted_head(
                    decision.ChoiceQuestion(examples=clean, temperature=req.temperature)
                )
                fit_ms = round((time.perf_counter() - t_fit) * 1000.0, 2)
                head_id = uuid.uuid4().hex[:10]
                self._fitted_heads[head_id] = FittedHeadEntry(
                    head_id=head_id,
                    classes=list(clean.keys()),
                    size_bytes=len(head_bytes),
                    fit_ms=fit_ms,
                    delegate=active,
                    raw_bytes=head_bytes,
                )
            else:
                raise HTTPException(
                    status_code=400,
                    detail="No fitted head cached. Click Fit Head first.",
                )

            q = decision.ChoiceQuestion(
                fitted_head=head_bytes,
                temperature=req.temperature,
            )
            t0 = time.perf_counter()
            res = dm.evaluate_choice(req.text, q)
            eval_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            sorted_probs = dict(
                sorted(res.probabilities.items(), key=lambda kv: kv[1], reverse=True)
            )
            return {
                "selected_key": res.selected_key,
                "probabilities": {k: round(float(v), 5) for k, v in sorted_probs.items()},
                "confidence": round(float(res.confidence), 5),
                "eval_ms": eval_ms,
                "fit_ms": fit_ms,
                "head_id": head_id,
                "size_bytes": len(head_bytes),
                "delegate": active,
                "backend_label": self._backend_label(active),
            }

    def close(self) -> None:
        with self._lock:
            for dm in self._engines.values():
                try:
                    dm.close()
                except Exception:
                    pass
            self._engines.clear()


class VisionService:
    """Optional lazy-loaded multimodal EmbeddingGemma 2 (440M text+vision) classifier."""

    MODEL_ID = "google/embeddinggemma-2"
    AD_GATE_CRITERIA: Dict[str, str] = {
        "ad_or_promo": (
            "Facebook sponsored advertisement, post with Ad label or Sponsored tag, "
            "See details or Shop Now button, studio product photo on plain background, "
            "brand promotional poster advertising a wallet, gadget, clothing, or consumer product"
        ),
        "organic_post": (
            "Personal Facebook status update, long text discussion, news or opinion post, "
            "code or software UI screenshot, meme, or candid everyday photo with no product sales pitch"
        ),
    }

    def __init__(self, gpu_name: Optional[str]) -> None:
        self.gpu_name = gpu_name
        self._lock = threading.Lock()
        self._model = None
        self._device: Optional[str] = None
        self._load_ms: float = 0.0
        self._criteria_cache: Dict[Tuple[str, Tuple[Tuple[str, str], ...], bool], Tuple[List[str], np.ndarray]] = {}
        self.available = (
            importlib.util.find_spec("torch") is not None
            and importlib.util.find_spec("sentence_transformers") is not None
            and importlib.util.find_spec("PIL") is not None
        )

    def _resolve_device(self, requested: Optional[DelegateName]) -> Tuple[DelegateName, str]:
        import torch

        want_gpu = (requested or "gpu") == "gpu"
        if want_gpu and torch.cuda.is_available():
            return "gpu", "cuda"
        return "cpu", "cpu"

    def _ensure_model_unlocked(self, requested: Optional[DelegateName]) -> Tuple[DelegateName, str, Optional[float]]:
        if not self.available:
            raise HTTPException(
                status_code=503,
                detail="Vision mode dependencies not installed. Run ./setup.sh --vision first.",
            )
        import torch
        from sentence_transformers import SentenceTransformer

        active_delegate, target_device = self._resolve_device(requested)
        just_loaded_ms: Optional[float] = None

        if self._model is None:
            t0 = time.perf_counter()
            dtype = torch.bfloat16 if target_device == "cuda" else torch.float32
            self._model = SentenceTransformer(
                self.MODEL_ID,
                device=target_device,
                token=False,
                config_kwargs={"audio_config": None},
                model_kwargs={"dtype": dtype},
            )
            self._device = target_device
            self._load_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            just_loaded_ms = self._load_ms
        elif self._device != target_device:
            t0 = time.perf_counter()
            dtype = torch.bfloat16 if target_device == "cuda" else torch.float32
            self._model.to(device=target_device, dtype=dtype)
            self._device = target_device
            self._load_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            just_loaded_ms = self._load_ms
            self._criteria_cache.clear()

        return active_delegate, target_device, just_loaded_ms

    def _backend_label(self, delegate: DelegateName) -> str:
        if delegate == "gpu":
            return f"PyTorch CUDA · {self.gpu_name}" if self.gpu_name else "PyTorch CUDA · GPU"
        return "PyTorch · CPU"

    def _get_criteria_matrix_unlocked(
        self,
        criteria: Dict[str, str],
        normalize_prior: bool,
        device: str,
    ) -> Tuple[List[str], np.ndarray, float]:
        key = (device, tuple(criteria.items()), normalize_prior)
        if key in self._criteria_cache:
            keys, mat = self._criteria_cache[key]
            return keys, mat, 0.0

        t0 = time.perf_counter()
        keys = list(criteria.keys())
        descs = list(criteria.values())
        vecs = np.asarray(
            self._model.encode(descs, normalize_embeddings=True, show_progress_bar=False),
            dtype=np.float32,
        )
        if normalize_prior and len(vecs) >= 2:
            vecs = vecs - vecs.mean(axis=0, keepdims=True)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            vecs = vecs / np.maximum(norms, 1e-8)

        if len(self._criteria_cache) >= 16:
            self._criteria_cache.pop(next(iter(self._criteria_cache)))
        self._criteria_cache[key] = (keys, vecs)
        prewarm_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return keys, vecs, prewarm_ms

    def run_vision(self, req: "VisionRequest") -> dict:
        criteria = {k.strip(): v.strip() for k, v in req.criteria.items() if k.strip() and v.strip()}
        if len(criteria) < 2:
            raise HTTPException(status_code=422, detail="Provide at least 2 non-empty criteria.")

        with self._lock:
            active_delegate, device, load_ms = self._ensure_model_unlocked(req.delegate)
            if req.prewarm_only:
                keys, _, prewarm_ms = self._get_criteria_matrix_unlocked(
                    criteria, req.normalize_prior, device
                )
                return {
                    "prewarm_only": True,
                    "prewarm_ms": prewarm_ms,
                    "load_ms": load_ms,
                    "delegate": active_delegate,
                    "backend_label": self._backend_label(active_delegate),
                    "classes": keys,
                }

            if not req.image_b64 and not req.text.strip():
                raise HTTPException(
                    status_code=422,
                    detail="Paste or upload an image (or enter text) to evaluate.",
                )

            payload: dict = {}
            if req.image_b64:
                from PIL import Image

                raw_b64 = req.image_b64.split(",", 1)[-1]
                try:
                    img_bytes = base64.b64decode(raw_b64)
                    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
                except Exception as exc:
                    raise HTTPException(status_code=422, detail=f"Invalid image data: {exc}") from exc
                payload["image"] = img
            if req.text.strip():
                payload["text"] = req.text.strip()

            keys, mat, prewarm_ms = self._get_criteria_matrix_unlocked(
                criteria, req.normalize_prior, device
            )
            t0 = time.perf_counter()
            inp = payload if "image" in payload else payload["text"]
            q_vec = np.asarray(
                self._model.encode(inp, normalize_embeddings=True, show_progress_bar=False),
                dtype=np.float32,
            )
            sims = mat @ q_vec
            temp = req.temperature if req.temperature > 0 else 0.07
            logits = (sims - float(np.max(sims))) / temp
            exps = np.exp(logits)
            probs = exps / float(np.sum(exps))
            eval_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            paired = sorted(
                ((k, float(p), float(s)) for k, p, s in zip(keys, probs, sims)),
                key=lambda x: x[1],
                reverse=True,
            )
            top_key = paired[0][0]
            margin = paired[0][1] - (paired[1][1] if len(paired) > 1 else 0.0)

            ad_gate_out = None
            if req.ad_gate:
                g_keys, g_mat, _ = self._get_criteria_matrix_unlocked(
                    self.AD_GATE_CRITERIA, True, device
                )
                g_sims = g_mat @ q_vec
                g_logits = (g_sims - float(np.max(g_sims))) / temp
                g_exps = np.exp(g_logits)
                g_probs = g_exps / float(np.sum(g_exps))
                g_map = {k: float(p) for k, p in zip(g_keys, g_probs)}
                p_ad = g_map.get("ad_or_promo", 0.0)
                ad_gate_out = {
                    "is_ad": p_ad >= 0.5,
                    "p_ad": round(p_ad, 5),
                    "p_organic": round(g_map.get("organic_post", 1.0 - p_ad), 5),
                }

            return {
                "selected_key": "ad_or_promo" if (ad_gate_out and ad_gate_out["is_ad"]) else top_key,
                "topic_selected_key": top_key,
                "ad_gate": ad_gate_out,
                "probabilities": {k: round(p, 5) for k, p, _ in paired},
                "similarities": {k: round(s, 4) for k, _, s in paired},
                "confidence": round(max(0.0, min(1.0, margin)), 5),
                "eval_ms": eval_ms,
                "prewarm_ms": prewarm_ms if prewarm_ms > 0 else None,
                "load_ms": load_ms,
                "delegate": active_delegate,
                "backend_label": self._backend_label(active_delegate),
            }


# --- Request Schemas ---

class DelegateRequest(BaseModel):
    delegate: DelegateName


class ChoiceRequest(BaseModel):
    text: str = ""
    criteria: Dict[str, str]
    normalize_prior: bool = True
    temperature: float = 0.0
    prewarm_only: bool = False
    delegate: Optional[DelegateName] = None


class BooleanRequest(BaseModel):
    text: str = ""
    condition: str
    threshold: float = Field(default=0.5, ge=0.01, le=0.99)
    normalize_prior: bool = True
    temperature: float = 0.0
    prewarm_only: bool = False
    delegate: Optional[DelegateName] = None


class ScoreRequest(BaseModel):
    text: str = ""
    rubric: List[str]
    temperature: float = 0.0
    delegate: Optional[DelegateName] = None


class SchemaRequest(BaseModel):
    text: str = ""
    boolean_condition: str = ""
    boolean_threshold: float = Field(default=0.5, ge=0.01, le=0.99)
    choice_criteria: Dict[str, str] = Field(default_factory=dict)
    score_rubric: List[str] = Field(default_factory=list)
    normalize_prior: bool = True
    prewarm_only: bool = False
    delegate: Optional[DelegateName] = None


class FewShotFitRequest(BaseModel):
    examples: Dict[str, List[str]]
    temperature: float = 0.0
    balance_class_weights: bool = True
    delegate: Optional[DelegateName] = None


class FewShotEvalRequest(BaseModel):
    text: str
    head_id: Optional[str] = None
    examples: Optional[Dict[str, List[str]]] = None
    temperature: float = 0.0
    delegate: Optional[DelegateName] = None


class VisionRequest(BaseModel):
    image_b64: Optional[str] = None
    text: str = ""
    criteria: Dict[str, str]
    normalize_prior: bool = True
    ad_gate: bool = True
    temperature: float = 0.0
    prewarm_only: bool = False
    delegate: Optional[DelegateName] = None


# --- App wiring ---

service = DecisionService(MODEL_PATH)
vision_service = VisionService(service.gpu_name)
app = FastAPI(title="EG2 Decision Workbench", version="1.2.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/status")
def api_status(delegate: Optional[DelegateName] = None) -> dict:
    st = service.status(delegate)
    st["vision_available"] = vision_service.available
    st["vision_loaded"] = vision_service._model is not None
    return st


@app.post("/api/delegate")
def api_delegate(req: DelegateRequest) -> dict:
    return service.select_delegate(req.delegate)


@app.post("/api/choice")
def api_choice(req: ChoiceRequest) -> dict:
    return service.run_choice(req)


@app.post("/api/boolean")
def api_boolean(req: BooleanRequest) -> dict:
    return service.run_boolean(req)


@app.post("/api/score")
def api_score(req: ScoreRequest) -> dict:
    return service.run_score(req)


@app.post("/api/schema")
def api_schema(req: SchemaRequest) -> dict:
    return service.run_schema(req)


@app.post("/api/fewshot/fit")
def api_fewshot_fit(req: FewShotFitRequest) -> dict:
    return service.fit_fewshot(req)


@app.post("/api/fewshot/eval")
def api_fewshot_eval(req: FewShotEvalRequest) -> dict:
    return service.eval_fewshot(req)


@app.post("/api/vision")
def api_vision(req: VisionRequest) -> dict:
    return vision_service.run_vision(req)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="127.0.0.1", port=8000, log_level="info")
