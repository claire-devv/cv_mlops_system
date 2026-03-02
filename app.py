"""
FastAPI application for serving the shape classification model.

This API exposes:

* `GET /health` – returns a simple OK status.
* `POST /predict` – accepts an image upload and returns whether it
  contains a circle or a square.
"""

import os
from io import BytesIO
from typing import Dict

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import cv2
import numpy as np
import joblib


MODEL_PATH = os.getenv("MODEL_PATH", "models/model.pkl")

try:
    model = joblib.load(MODEL_PATH)
except Exception as exc:
    raise RuntimeError(f"Failed to load model from {MODEL_PATH}: {exc}")

app = FastAPI(title="Shape Classification API")


def preprocess(file_bytes: bytes, img_size=(64, 64)) -> np.ndarray:
    np_arr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Invalid image data")
    img = cv2.resize(img, img_size)
    return (img.flatten() / 255.0).reshape(1, -1)


@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...)) -> JSONResponse:
    try:
        content = await file.read()
        features = preprocess(content)
        pred = model.predict(features)[0]
        proba = model.predict_proba(features)[0].max()
        label = "circle" if pred == 1 else "square"
        return JSONResponse({"prediction": label, "confidence": float(proba)})
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))