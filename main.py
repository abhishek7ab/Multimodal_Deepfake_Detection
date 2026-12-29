from __future__ import annotations

from fastapi import FastAPI, File, UploadFile
from fastapi.responses import RedirectResponse

from api_uploads import run_prediction

from audio_model.audio_predict import predict_audio_bytes
from image_model.image_predict import predict_image_bytes
from video_model.video_predict import predict_video_bytes


app = FastAPI(title="Multimodal Deepfake Detection API", version="2.0.0")


@app.get("/", include_in_schema=False)
def root():
    return RedirectResponse(url="/docs")


@app.get("/health")
def healthcheck() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/image/predict")
def image_predict(file: UploadFile = File(...)) -> dict:
    return run_prediction(file, "image", predict_image_bytes)


@app.post("/audio/predict")
def audio_predict(file: UploadFile = File(...)) -> dict:
    return run_prediction(file, "audio", predict_audio_bytes)


@app.post("/video/predict")
def video_predict(file: UploadFile = File(...)) -> dict:
    return run_prediction(file, "video", predict_video_bytes)
