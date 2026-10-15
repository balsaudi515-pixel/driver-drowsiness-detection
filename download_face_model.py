"""Download the official Google-hosted MediaPipe Face Landmarker model."""
from pathlib import Path
from urllib.request import urlretrieve

OFFICIAL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
MODEL_PATH = Path(__file__).resolve().parent / "face_landmarker.task"

if MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 0:
    print(f"Already downloaded: {MODEL_PATH}")
else:
    print("Downloading Face Landmarker from Google MediaPipe...")
    try:
        urlretrieve(OFFICIAL_URL, MODEL_PATH)
    except Exception:
        MODEL_PATH.unlink(missing_ok=True)
        raise
    print(f"Saved: {MODEL_PATH} ({MODEL_PATH.stat().st_size:,} bytes)")
