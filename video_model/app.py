from __future__ import annotations

from fastapi import FastAPI, File, UploadFile

from api_uploads import run_prediction

from .video_predict import predict_video_bytes


app = FastAPI(title="Video Deepfake Detection Service", version="2.0.0")


@app.get("/health")
def healthcheck() -> dict[str, str]:
    return {"status": "ok", "modality": "video"}


@app.post("/predict")
def predict(file: UploadFile = File(...)) -> dict:
    return run_prediction(file, "video", predict_video_bytes)
