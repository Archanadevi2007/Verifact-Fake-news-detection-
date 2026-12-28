"""FastAPI backend for VeriFact — Fake News Detector.

Serves the responsive single-page frontend from `static/` alongside the
REST API endpoints:
  - GET  /             -> main web interface
  - GET  /api/health   -> model status and evaluation metadata
  - POST /api/predict  -> real/fake classification, confidence & key signals
"""

from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from preprocess import clean_text, combine_title_and_text, compute_reading_stats
from train_model import (
    INT_TO_LABEL,
    METADATA_PATH,
    MODEL_PATH,
    VECTORIZER_PATH,
    train_and_save,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("verifact")

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

MIN_CHARS = 15
MIN_WORDS = 4
MAX_KEYWORDS = 8

# Runtime model state populated during FastAPI lifespan startup.
STATE: dict[str, Any] = {
    "vectorizer": None,
    "model": None,
    "coef": None,
    "feature_names": None,
    "metadata": {},
}


def extract_linear_coefficients(model: Any) -> np.ndarray | None:
    """Extract 1D linear weights for TF-IDF x coefficient explanations."""
    if hasattr(model, "coef_"):
        coef = np.asarray(model.coef_)
        return coef[0] if coef.ndim == 2 else coef

    # Handle CalibratedClassifierCV wrapping LinearSVC or similar linear estimators.
    calibrated = getattr(model, "calibrated_classifiers_", None)
    if calibrated:
        coefs = []
        for wrapper in calibrated:
            est = getattr(wrapper, "estimator", None)
            if est is not None and hasattr(est, "coef_"):
                arr = np.asarray(est.coef_)
                coefs.append(arr[0] if arr.ndim == 2 else arr)
        if coefs:
            return np.mean(np.vstack(coefs), axis=0)

    return None


def load_artifacts() -> None:
    """Load vectorizer, model, and metadata—auto-training if artifacts are absent."""
    if not VECTORIZER_PATH.exists() or not MODEL_PATH.exists():
        logger.warning("Model artifacts missing. Running train_model.py automatically...")
        train_and_save()

    vectorizer = joblib.load(VECTORIZER_PATH)
    model = joblib.load(MODEL_PATH)

    metadata: dict[str, Any] = {}
    if METADATA_PATH.exists():
        try:
            metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            logger.warning("Could not parse metadata.json; continuing with defaults.")

    STATE["vectorizer"] = vectorizer
    STATE["model"] = model
    STATE["coef"] = extract_linear_coefficients(model)
    STATE["feature_names"] = np.asarray(vectorizer.get_feature_names_out())
    STATE["metadata"] = metadata
    logger.info(
        "Loaded model '%s' | accuracy=%s%% | vocab=%d",
        metadata.get("model_name", type(model).__name__),
        metadata.get("accuracy", "N/A"),
        len(STATE["feature_names"]),
    )


def compute_top_keywords(tfidf_row: Any, top_k: int = MAX_KEYWORDS) -> list[dict[str, Any]]:
    """Rank top input words/bigrams using TF-IDF * linear model coefficient."""
    coef: np.ndarray | None = STATE.get("coef")
    feature_names: np.ndarray | None = STATE.get("feature_names")

    indices = tfidf_row.indices
    values = tfidf_row.data
    if indices.size == 0:
        return []

    if coef is None or feature_names is None:
        order = np.argsort(values)[::-1][:top_k]
        return [
            {
                "word": str(feature_names[indices[i]]) if feature_names is not None else "",
                "direction": "NEUTRAL",
                "score": round(float(values[i]), 4),
                "contribution": round(float(values[i]), 4),
            }
            for i in order
        ]

    contributions = values * coef[indices]
    order = np.argsort(np.abs(contributions))[::-1]

    # Prefer nonzero contributions; fall back to highest TF-IDF if all are near zero.
    selected: list[dict[str, Any]] = []
    for pos in order:
        feat_idx = int(indices[pos])
        contrib = float(contributions[pos])
        if abs(contrib) < 1e-6:
            continue
        selected.append(
            {
                "word": str(feature_names[feat_idx]),
                "direction": "REAL" if contrib > 0 else "FAKE",
                "score": round(abs(contrib), 4),
                "contribution": round(contrib, 4),
            }
        )
        if len(selected) >= top_k:
            break

    return selected


def predict_probabilities(model: Any, X: Any) -> tuple[float, float]:
    """Return (prob_fake, prob_real) as floats in [0, 1]."""
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]
        return float(probs[0]), float(probs[1])

    if hasattr(model, "decision_function"):
        score = float(model.decision_function(X)[0])
        prob_real = float(1.0 / (1.0 + np.exp(-score)))
        return 1.0 - prob_real, prob_real

    pred = int(model.predict(X)[0])
    return (1.0, 0.0) if pred == 0 else (0.0, 1.0)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_artifacts()
    yield
    logger.info("VeriFact shutting down cleanly.")


app = FastAPI(
    title="VeriFact — Fake News Detector",
    description="Lightweight offline ML API for news credibility classification.",
    version="1.0.0",
    lifespan=lifespan,
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class PredictRequest(BaseModel):
    title: str = Field(default="", max_length=500, description="Optional article headline.")
    text: str = Field(default="", max_length=25000, description="Article body or text snippet.")


class KeywordSignal(BaseModel):
    word: str
    direction: str
    score: float
    contribution: float


class PredictResponse(BaseModel):
    prediction: str
    confidence: float
    probabilities: dict[str, float]
    top_keywords: list[KeywordSignal]
    word_count: int
    read_time_sec: int
    cleaned_token_count: int
    model_name: str


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "error": "Invalid request payload.",
            "detail": "Send a JSON body containing optional 'title' and 'text' strings.",
            "fields": [err.get("loc", []) for err in exc.errors()],
        },
    )


@app.exception_handler(Exception)
async def global_exception_handler(_request: Request, exc: Exception):
    logger.exception("Unhandled server error: %s", exc)
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error.",
            "detail": "Unable to complete the request right now. Please try again.",
        },
    )


@app.get("/", include_in_schema=False)
async def serve_index() -> FileResponse:
    """Serve the single-page VeriFact frontend."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_path)


@app.get("/api/health")
async def health_check() -> dict[str, Any]:
    """Return server readiness, model metadata, and evaluation accuracy."""
    loaded = STATE.get("model") is not None and STATE.get("vectorizer") is not None
    meta = STATE.get("metadata") or {}
    return {
        "status": "ok" if loaded else "degraded",
        "model_loaded": loaded,
        "model_name": meta.get("model_name", "unknown"),
        "accuracy": meta.get("accuracy"),
        "precision": meta.get("precision"),
        "recall": meta.get("recall"),
        "f1_score": meta.get("f1_score"),
        "cv_accuracy_mean": meta.get("cv_accuracy_mean"),
        "dataset_path": meta.get("dataset_path"),
        "dataset_size": meta.get("dataset_size"),
        "vocab_size": meta.get("vocab_size"),
        "model_size_kb": meta.get("model_size_kb"),
        "vectorizer_size_kb": meta.get("vectorizer_size_kb"),
        "trained_at": meta.get("trained_at"),
        "classes": meta.get("classes", [INT_TO_LABEL[0], INT_TO_LABEL[1]]),
    }


@app.post("/api/predict", response_model=PredictResponse)
async def predict_news(payload: PredictRequest) -> PredictResponse:
    """Classify a news headline/article as REAL or FAKE with keyword signals."""
    if STATE.get("model") is None or STATE.get("vectorizer") is None:
        raise HTTPException(
            status_code=503,
            detail="ML model is not loaded. Run train_model.py and restart the server.",
        )

    title = payload.title.strip()
    text = payload.text.strip()
    combined = combine_title_and_text(title, text)
    word_count, read_time_sec = compute_reading_stats(title, text)

    if len(combined) < MIN_CHARS or word_count < MIN_WORDS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Please enter at least {MIN_WORDS} words and {MIN_CHARS} characters "
                "of headline or article text for a reliable analysis."
            ),
        )

    cleaned = clean_text(combined)
    cleaned_tokens = cleaned.split() if cleaned else []
    if len(cleaned_tokens) < 2:
        raise HTTPException(
            status_code=400,
            detail=(
                "Too few meaningful words remained after cleaning URLs, punctuation, "
                "and common stopwords. Please provide a longer news snippet."
            ),
        )

    vectorizer = STATE["vectorizer"]
    model = STATE["model"]
    features = vectorizer.transform([cleaned])

    prob_fake, prob_real = predict_probabilities(model, features)
    pred_idx = 1 if prob_real >= prob_fake else 0
    prediction = INT_TO_LABEL[pred_idx]
    confidence = round((prob_real if pred_idx == 1 else prob_fake) * 100.0, 1)

    top_keywords = compute_top_keywords(features[0], top_k=MAX_KEYWORDS)
    model_name = (STATE.get("metadata") or {}).get("model_name", type(model).__name__)

    return PredictResponse(
        prediction=prediction,
        confidence=confidence,
        probabilities={
            "real": round(prob_real * 100.0, 1),
            "fake": round(prob_fake * 100.0, 1),
        },
        top_keywords=[KeywordSignal(**kw) for kw in top_keywords],
        word_count=word_count,
        read_time_sec=read_time_sec,
        cleaned_token_count=len(cleaned_tokens),
        model_name=model_name,
    )
