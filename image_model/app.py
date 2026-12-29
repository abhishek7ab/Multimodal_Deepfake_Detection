from __future__ import annotations

from fastapi import FastAPI, File, UploadFile

from api_uploads import run_prediction

from .image_predict import predict_image_bytes


app = FastAPI(title="Image Deepfake Detection Service", version="2.0.0")


@app.get("/health")
def healthcheck() -> dict[str, str]:
    return {"status": "ok", "modality": "image"}


@app.post("/predict")
def predict(file: UploadFile = File(...)) -> dict:
    return run_prediction(file, "image", predict_image_bytes)
