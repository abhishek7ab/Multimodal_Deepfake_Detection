# Multimodal Deepfake Detection System



## 🌐 Live Deployment
[DeepGuard Streamlit demo](https://multimodaldeepfakedetection-fwyv3uecaawyswbwcais8c.streamlit.app/) (existing deployment; not verified against this branch).

DeepGuard is an experimental research tool for assessing potential deepfake indicators across three modalities:

This repository is a fork of [the original team project](https://github.com/GaneshDeshmukh05/Multimodal_Deepfake_Detection). See [CONTRIBUTING.md](CONTRIBUTING.md) and [SECURITY.md](SECURITY.md). No repository-wide LICENSE file is present; confirm reuse rights with the original contributors and dataset/model owners.


- Image
- Audio
- Video

The repository includes:

- A FastAPI app with unified prediction endpoints in `main.py`
- A Streamlit interface in `streamlit_app.py`
- Separate modality modules under `image_model/`, `audio_model/`, and `video_model/`
- Saved model files for legacy image and audio inference

## Project Structure

```text
.
|-- audio_model/
|-- frontend/
|-- image_model/
|-- video_model/
|-- config.py
|-- main.py
|-- requirements.txt
`-- streamlit_app.py
```

## How It Works

- Image detection loads a Keras model from `image_model/`
- Audio detection extracts MFCC or log-mel features, then runs a Keras model from `audio_model/`
- Video detection samples frames and uses the image model as a frame-level ensemble; it combines visual (60%) and audio (40%) scores when audio analysis succeeds

The app normalizes predictions into the common [REAL, FAKE] class order. These are model labels rather than a verified authenticity decision. The scores are not calibrated real-world probabilities.

- `REAL`
- `FAKE`

## Requirements

- Python 3.11 (matches the deployment configuration)
- `pip` and Git LFS
- Downloadable model artifacts (the small .keras/.h5 files in Git are LFS pointers)

Install dependencies:

```bash
git lfs install
git clone https://github.com/abhishek7ab/Multimodal_Deepfake_Detection.git
cd Multimodal_Deepfake_Detection
git lfs pull
python -m venv .venv
# Activate .venv for your shell, then:
python -m pip install -r requirements.txt
```

## Run the Streamlit App

This is the easiest way to use the project locally.

```bash
streamlit run streamlit_app.py
```

The UI lets you upload:

- Images: `jpg`, `jpeg`, `png`, `bmp`
- Audio: `wav`, `mp3`, `m4a`, `flac`
- Video: `mp4`, `avi`, `mov`, `mkv`

## Run the FastAPI App

Start the unified API:

```bash
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

Useful routes:

- `GET /health`
- `POST /image/predict`
- `POST /audio/predict`
- `POST /video/predict`

Swagger docs will be available at:

```text
http://127.0.0.1:8000/docs
```

## Example API Usage

Image prediction:

```bash
curl -X POST "http://127.0.0.1:8000/image/predict" -F "file=@sample.jpg"
```

Audio prediction:

```bash
curl -X POST "http://127.0.0.1:8000/audio/predict" -F "file=@sample.wav"
```

Video prediction:

```bash
curl -X POST "http://127.0.0.1:8000/video/predict" -F "file=@sample.mp4"
```

Illustrative response fields (example, not a measured evaluation):

```json
{
  "modality": "image",
  "label": "REAL",
  "class_index": 0,
  "confidence": 0.91,
  "threshold": 0.5,
  "raw_probabilities": [0.91, 0.09],
  "model_source": "image_model/deepfake_cnn.keras"
}
```

## Configuration

Runtime settings are defined in `config.py` and can be overridden with environment variables.

Important options include:

- `IMAGE_WIDTH`
- `IMAGE_HEIGHT`
- `IMAGE_THRESHOLD`
- `AUDIO_SAMPLE_RATE`
- `AUDIO_TARGET_SAMPLES`
- `AUDIO_NUM_MFCC`
- `AUDIO_MAX_FRAMES`
- `AUDIO_THRESHOLD`
- `VIDEO_FRAME_COUNT`
- `VIDEO_FRAME_STRIDE`
- `VIDEO_THRESHOLD`

## Model Notes

The code supports both newer and legacy model naming conventions.

- Image loader checks for `image_model/efficientnet_deepfake.keras` first, then falls back to `image_model/deepfake_cnn.keras`
- Audio loader checks for `audio_model/audio_classifier.keras`, then falls back to legacy weights or legacy model files
- Video inference currently reuses the image model on sampled video frames

The legacy image and audio models are tracked through Git LFS. If loading fails, verify that real artifacts were downloaded and that you have permission to use them.

## Run checks without loading ML models

```bash
python -m pip install "numpy<2" fastapi httpx python-multipart
python -m unittest discover -s tests -v
```

The lightweight tests cover score validation, upload identity and HTTP boundary behavior using mocked model inference. They do not measure detector accuracy.

Application upload limits are 10 MiB (image), 25 MiB (audio) and 100 MiB (video). The unified and individual FastAPI endpoints return HTTP 400 for empty uploads, HTTP 413 for larger files and a generic HTTP 500 for inference errors. These checks occur after initial multipart parsing; enforce upstream request-body limits separately.

## Limitations

- False positives and false negatives can occur for every modality. A REAL label is not proof of authenticity.
- Face and frame sampling may miss manipulation elsewhere in a video; the 60/40 fusion weights are heuristic, not a published calibration.
- Grad-CAM visualizes model attention; it is not a localization guarantee.
- The health endpoint indicates server liveness, not that models have loaded or been validated.
- Test only with synthetic or consented media. Read [security and privacy guidance](SECURITY.md) before deploying.

## Additional Files

- `frontend/app.py` is a separate Streamlit frontend that expects individual image/audio/video services running on container-style hostnames
- `image_model/app.py`, `audio_model/app.py`, and `video_model/app.py` expose per-modality FastAPI services with `/predict` endpoints

## Notes

- Video inference may be slower because frames are sampled and evaluated one by one
- Audio and video uploads are temporarily written to disk during preprocessing
- Some notebook files are included for experimentation and training history
