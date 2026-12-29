from __future__ import annotations

from fastapi import FastAPI, File, UploadFile

from api_uploads import run_prediction

from .audio_predict import predict_audio_bytes


app = FastAPI(title="Audio Deepfake Detection Service", version="2.0.0")


@app.get("/health")
def healthcheck() -> dict[str, str]:
    return {"status": "ok", "modality": "audio"}


@app.post("/predict")
def predict(file: UploadFile = File(...)) -> dict:
    return run_prediction(file, "audio", predict_audio_bytes)
