import re
from functools import lru_cache
from pathlib import Path
from typing import Dict

import joblib
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field


MODEL_PATH = Path("artifacts/model.joblib")


class IntentRequest(BaseModel):
    sentence: str = Field(..., min_length=1, description="Input sentence to classify")


class IntentResponse(BaseModel):
    intent: str
    confidence: float
    probabilities: Dict[str, float]


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


@lru_cache(maxsize=1)
def get_pipeline():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at '{MODEL_PATH}'. Run 'python train_model.py' first."
        )
    payload = joblib.load(MODEL_PATH)
    return payload["pipeline"]


app = FastAPI(title="Intent Classification API", version="1.0.0")


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/intent", response_model=IntentResponse)
def detect_intent(request: IntentRequest) -> IntentResponse:
    sentence = normalize_text(request.sentence)
    if not sentence:
        raise HTTPException(status_code=400, detail="sentence cannot be empty")

    try:
        pipeline = get_pipeline()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    probabilities = pipeline.predict_proba([sentence])[0]
    labels = pipeline.classes_
    confidence_map = {label: float(score) for label, score in zip(labels, probabilities)}
    best_intent = max(confidence_map, key=confidence_map.get)

    return IntentResponse(
        intent=best_intent,
        confidence=confidence_map[best_intent],
        probabilities=confidence_map,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=False)
