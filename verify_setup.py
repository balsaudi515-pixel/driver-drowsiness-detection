"""Check local files and model/metadata alignment before starting the webcam."""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import sklearn

ROOT = Path(__file__).resolve().parent
FEATURES = ["PERCLOS", "Blink_Duration", "Eye_Velocity", "Relative_Pitch", "Blink_Rate"]
MODEL = ROOT / "driver_drowsiness_final_random_forest.joblib"
METADATA = ROOT / "driver_drowsiness_final_random_forest_metadata.json"
FACE_MODEL = ROOT / "face_landmarker.task"

for file in (MODEL, METADATA, FACE_MODEL):
    if not file.is_file():
        sys.exit(f"MISSING: {file.name} (see README.md)")

with METADATA.open(encoding="utf-8") as handle:
    metadata = json.load(handle)
if metadata.get("features_in_order") != FEATURES:
    sys.exit("ERROR: Metadata feature list differs from implementation")

print("scikit-learn:", sklearn.__version__)
if sklearn.__version__ != "1.6.1":
    sys.exit("ERROR: This model was serialized in scikit-learn 1.6.1")

model = joblib.load(MODEL)  # Only load models from trusted sources.
if list(model.classes_) != [0, 10]:
    sys.exit(f"ERROR: Unexpected classes {model.classes_}")
if model.n_features_in_ != len(FEATURES):
    sys.exit(f"ERROR: Unexpected feature count {model.n_features_in_}")

sample = np.array([[15.0, 0.2, 0.02, 2.0, 12.0]], dtype=float)
print("Sample prediction class:", int(model.predict(sample)[0]))
print("PASS: Model, metadata, and face model paths are ready.")
