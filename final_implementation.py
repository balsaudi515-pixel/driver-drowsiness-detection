import csv
from pathlib import Path
from collections import deque
import json
import time
import warnings

import cv2
import joblib
import mediapipe as mp
import numpy as np


# ============================================================
# FILES
# ============================================================

MODEL_PATH = Path(
    "driver_drowsiness_final_random_forest.joblib"
)

METADATA_PATH = Path(
    "driver_drowsiness_final_random_forest_metadata.json"
)

FACE_MODEL_PATH = Path(
    "face_landmarker.task"
)
LOG_PATH = Path("live_drowsiness_log.csv")
EXPECTED_FEATURES = [
    "PERCLOS",
    "Blink_Duration",
    "Eye_Velocity",
    "Relative_Pitch",
    "Blink_Rate",
]
LOG_COLUMNS = [
    "Time_Sec",
    "Stage",
    "True_State",
    "Raw_Prediction",
    "Raw_Confidence",
    "Safety_Rule_Triggered",
    "Safety_Override_Applied",
    "Active_Closure_Duration",
    "Candidate_Decision",
    "Safety_Consecutive_Count",
    "RF_Consecutive_Count",
    "Final_Decision",
    "PERCLOS",
    "Blink_Duration",
    "Eye_Velocity",
    "Relative_Pitch",
    "Blink_Rate",
]


# Ground-truth label used only for controlled evaluation runs.
# Leave this as "UNLABELED" during normal deployment.
# Change it to "ALERT" or "DROWSY" only for a single-state test.
TRUE_STATE = "UNLABELED"

if TRUE_STATE not in {"ALERT", "DROWSY", "UNLABELED"}:
    raise ValueError(
        'TRUE_STATE must be "ALERT", "DROWSY", or "UNLABELED".'
    )


# ============================================================
# SETTINGS USED DURING DATASET EXTRACTION
# ============================================================

FRAME_SKIP = 2
CALIBRATION_SECONDS = 20.0
WINDOW_SECONDS = 30.0
OUTPUT_SECONDS = 1.0
PITCH_WINDOW_SECONDS = 3.0
FULL_SYSTEM_START_TIME = CALIBRATION_SECONDS + WINDOW_SECONDS

EAR_FACTOR = 0.75
MIN_BLINK_SECONDS = 0.08
MAX_NORMAL_BLINK_SECONDS = 1.0
MIN_CALIBRATION_SAMPLES = 30
MIN_VALID_FACE_SECONDS = 15.0
MIN_WINDOW_FRACTION = 0.8

# Experimental safety layer derived from the controlled live tests.
# The Random Forest remains unchanged; this rule only affects the final
# system decision and is logged separately for transparent evaluation.
PERCLOS_SAFETY_THRESHOLD = 25.0
BLINK_DURATION_SAFETY_THRESHOLD = 1.0

# Once the safety path is CONFIRMED, keep the safety alarm active for
# this many seconds after the most recent confirmed safety decision.
SAFETY_COOLDOWN_SECONDS = 6.0

# Confirmation is intentionally different for the two decision paths.
# Direct safety evidence is confirmed faster, while the Random Forest must
# remain DROWSY for longer before it can activate the final alarm by itself.
SAFETY_CONFIRMATION_COUNT = 3
RF_CONFIRMATION_COUNT = 5


# ============================================================
# MEDIAPIPE LANDMARKS
# ============================================================

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

POSE_POINTS = [1, 152, 33, 263, 61, 291]

FACE_3D_MODEL = np.array(
    [
        [0.0, 0.0, 0.0],
        [0.0, -330.0, -65.0],
        [-225.0, 170.0, -135.0],
        [225.0, 170.0, -135.0],
        [-150.0, -150.0, -125.0],
        [150.0, -150.0, -125.0],
    ],
    dtype=np.float64,
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def distance(point_a, point_b):
    return float(
        np.linalg.norm(point_a - point_b)
    )


def eye_aspect_ratio(points, indices):
    p1, p2, p3, p4, p5, p6 = [
        points[index] for index in indices
    ]

    width = distance(p1, p4)

    if width < 1e-8:
        return np.nan

    return (
        distance(p2, p6)
        + distance(p3, p5)
    ) / (2.0 * width)


def calculate_ear(points):
    left_ear = eye_aspect_ratio(
        points,
        LEFT_EYE,
    )

    right_ear = eye_aspect_ratio(
        points,
        RIGHT_EYE,
    )

    if not np.isfinite(left_ear):
        return np.nan

    if not np.isfinite(right_ear):
        return np.nan

    return float(
        (left_ear + right_ear) / 2.0
    )


def wrap_angle(angle):
    return float(
        (angle + 180.0) % 360.0 - 180.0
    )


def calculate_pitch(points, width, height):
    image_points = np.array(
        [points[index] for index in POSE_POINTS],
        dtype=np.float64,
    )

    focal_length = float(width)

    camera_matrix = np.array(
        [
            [focal_length, 0.0, width / 2.0],
            [0.0, focal_length, height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    success, rotation_vector, _ = cv2.solvePnP(
        FACE_3D_MODEL,
        image_points,
        camera_matrix,
        np.zeros((4, 1), dtype=np.float64),
        flags=cv2.SOLVEPNP_ITERATIVE,
    )

    if not success:
        return np.nan

    rotation_matrix, _ = cv2.Rodrigues(
        rotation_vector
    )

    pitch = cv2.RQDecomp3x3(
        rotation_matrix
    )[0][0]

    return wrap_angle(float(pitch))


def remove_old(queue, current_time, seconds):
    while (
        queue
        and current_time - queue[0][0] > seconds
    ):
        queue.popleft()


def draw_text(frame, text, y_position, scale=0.65):
    cv2.putText(
        frame,
        text,
        (15, y_position),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )


# ============================================================
# CHECK AND LOAD FILES
# ============================================================

for required_path in [
    MODEL_PATH,
    METADATA_PATH,
    FACE_MODEL_PATH,
]:
    if not required_path.exists():
        raise FileNotFoundError(
            f"Missing required file:\n"
            f"{required_path.resolve()}"
        )


model = joblib.load(MODEL_PATH)

with open(
    METADATA_PATH,
    "r",
    encoding="utf-8",
) as metadata_file:
    metadata = json.load(metadata_file)


saved_features = metadata.get(
    "features_in_order"
)

if saved_features != EXPECTED_FEATURES:
    raise ValueError(
        "The saved feature order does not match.\n"
        f"Expected: {EXPECTED_FEATURES}\n"
        f"Found: {saved_features}"
    )


warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names",
)


# ============================================================
# CREATE MEDIAPIPE FACE LANDMARKER
# ============================================================

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = (
    mp.tasks.vision.FaceLandmarkerOptions
)
RunningMode = mp.tasks.vision.RunningMode

landmarker_options = FaceLandmarkerOptions(
    base_options=BaseOptions(
        model_asset_path=str(FACE_MODEL_PATH)
    ),
    running_mode=RunningMode.VIDEO,
    num_faces=1,
    min_face_detection_confidence=0.5,
    min_face_presence_confidence=0.5,
    min_tracking_confidence=0.5,
)


# ============================================================
# OPEN CAMERA
# ============================================================

camera = cv2.VideoCapture(
    0,
    cv2.CAP_DSHOW,
)

if not camera.isOpened():
    raise RuntimeError(
        "The laptop camera could not be opened."
    )

camera.set(
    cv2.CAP_PROP_FRAME_WIDTH,
    640,
)

camera.set(
    cv2.CAP_PROP_FRAME_HEIGHT,
    480,
)

camera_fps = camera.get(
    cv2.CAP_PROP_FPS
)

if (
    not np.isfinite(camera_fps)
    or camera_fps <= 1.0
):
    camera_fps = 30.0

processed_frame_duration = (
    FRAME_SKIP / camera_fps
)


# ============================================================
# LIVE STATE
# ============================================================

calibration_ears = []
calibration_pitches = []

feature_ear_threshold = None
blink_rate_ear_threshold = None
neutral_pitch = None

closed_values = deque()
velocity_values = deque()
blink_duration_events = deque()
pitch_values = deque()

blink_rate_events = deque()
valid_face_values = deque()

previous_ear = None
previous_time = None

feature_blink_start = None
rate_blink_start = None
active_closure_duration = 0.0

frame_number = 0
last_timestamp_ms = -1

next_output_time = FULL_SYSTEM_START_TIME
next_early_safety_time = CALIBRATION_SECONDS

raw_prediction_text = "Waiting"
candidate_prediction_text = "Waiting"
prediction_text = "Waiting"
prediction_confidence = None
safety_override_applied = False
safety_consecutive_count = 0
rf_consecutive_count = 0

# Timestamp until which a confirmed safety alarm must remain active.
# The hold starts only AFTER the normal safety confirmation count is met.
safety_alarm_hold_until = 0.0
safety_rule_triggered = False

last_features = None
last_face_detected = False

start_time = time.perf_counter()


# ============================================================
# LIVE PROCESSING
# ============================================================

print("Live drowsiness test started.")
print(f"True state for this run: {TRUE_STATE}")
print("Keep your face visible.")
print("Press Q inside the camera window to stop.")

log_file = None
log_writer = None

try:
    # Open the CSV once and reuse the writer for every prediction.
    log_file = open(
        LOG_PATH,
        "w",
        newline="",
        encoding="utf-8",
    )
    log_writer = csv.DictWriter(
        log_file,
        fieldnames=LOG_COLUMNS,
    )
    log_writer.writeheader()
    log_file.flush()

    with FaceLandmarker.create_from_options(
        landmarker_options
    ) as landmarker:

        while True:
            success, frame = camera.read()

            if not success or frame is None:
                print("A camera frame could not be read.")
                break

            current_time = (
                time.perf_counter() - start_time
            )

            frame_number += 1

            should_process = (
                frame_number % FRAME_SKIP == 0
            )

            if should_process:
                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB,
                )

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=np.ascontiguousarray(
                        rgb_frame
                    ),
                )

                timestamp_ms = int(
                    round(current_time * 1000.0)
                )

                timestamp_ms = max(
                    timestamp_ms,
                    last_timestamp_ms + 1,
                )

                last_timestamp_ms = timestamp_ms

                result = landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms,
                )

                last_face_detected = bool(
                    result.face_landmarks
                )

                if not last_face_detected:
                    previous_ear = None
                    previous_time = None
                    feature_blink_start = None
                    rate_blink_start = None
                    active_closure_duration = 0.0

                else:
                    height, width = frame.shape[:2]

                    points = np.array(
                        [
                            [
                                landmark.x * width,
                                landmark.y * height,
                            ]
                            for landmark
                            in result.face_landmarks[0]
                        ],
                        dtype=np.float64,
                    )

                    ear = calculate_ear(points)

                    pitch = calculate_pitch(
                        points,
                        width,
                        height,
                    )

                    if np.isfinite(ear):

                        # ------------------------------------
                        # First 20 seconds: calibration
                        # ------------------------------------

                        if (
                            current_time
                            < CALIBRATION_SECONDS
                        ):
                            calibration_ears.append(
                                ear
                            )

                            if np.isfinite(pitch):
                                calibration_pitches.append(
                                    pitch
                                )

                        else:

                            # --------------------------------
                            # Finish calibration once
                            # --------------------------------

                            if (
                                feature_ear_threshold
                                is None
                            ):
                                if (
                                    len(calibration_ears)
                                    < MIN_CALIBRATION_SAMPLES
                                ):
                                    raise RuntimeError(
                                        "Not enough valid face "
                                        "samples during calibration. "
                                        "Restart and keep your face "
                                        "visible for the first "
                                        "20 seconds."
                                    )

                                ear_reference = float(
                                    np.percentile(
                                        calibration_ears,
                                        90,
                                    )
                                )

                                feature_ear_threshold = (
                                    EAR_FACTOR
                                    * ear_reference
                                )

                                blink_rate_ear_threshold = (
                                    EAR_FACTOR
                                    * float(
                                        np.median(
                                            calibration_ears
                                        )
                                    )
                                )

                                neutral_pitch = (
                                    float(
                                        np.median(
                                            calibration_pitches
                                        )
                                    )
                                    if calibration_pitches
                                    else 0.0
                                )

                                print(
                                    "Calibration completed:"
                                )

                                print(
                                    "Feature EAR threshold:",
                                    round(
                                        feature_ear_threshold,
                                        4,
                                    ),
                                )

                                print(
                                    "Blink-rate threshold:",
                                    round(
                                        blink_rate_ear_threshold,
                                        4,
                                    ),
                                )

                                print(
                                    "Neutral pitch:",
                                    round(
                                        neutral_pitch,
                                        2,
                                    ),
                                )

                            closed_for_features = (
                                ear
                                < feature_ear_threshold
                            )

                            closed_for_blink_rate = (
                                ear
                                < blink_rate_ear_threshold
                            )

                            # --------------------------------
                            # PERCLOS
                            # --------------------------------

                            closed_values.append(
                                (
                                    current_time,
                                    int(
                                        closed_for_features
                                    ),
                                )
                            )

                            remove_old(
                                closed_values,
                                current_time,
                                WINDOW_SECONDS,
                            )

                            # --------------------------------
                            # Eye velocity
                            # --------------------------------

                            if (
                                previous_ear is not None
                                and previous_time is not None
                            ):
                                delta_time = (
                                    current_time
                                    - previous_time
                                )

                                if delta_time > 0:
                                    velocity_values.append(
                                        (
                                            current_time,
                                            abs(
                                                ear
                                                - previous_ear
                                            )
                                            / delta_time,
                                        )
                                    )

                            previous_ear = ear
                            previous_time = current_time

                            remove_old(
                                velocity_values,
                                current_time,
                                WINDOW_SECONDS,
                            )

                            # --------------------------------
                            # Blink duration feature
                            # --------------------------------

                            if closed_for_features:
                                if (
                                    feature_blink_start
                                    is None
                                ):
                                    feature_blink_start = (
                                        current_time
                                    )

                                active_closure_duration = (
                                    current_time
                                    - feature_blink_start
                                )

                            elif (
                                feature_blink_start
                                is not None
                            ):
                                duration = (
                                    current_time
                                    - feature_blink_start
                                )

                                if (
                                    duration
                                    >= MIN_BLINK_SECONDS
                                ):
                                    blink_duration_events.append(
                                        (
                                            current_time,
                                            duration,
                                        )
                                    )

                                feature_blink_start = None
                                active_closure_duration = 0.0
                            else:
                                active_closure_duration = 0.0

                            remove_old(
                                blink_duration_events,
                                current_time,
                                WINDOW_SECONDS,
                            )

                            # --------------------------------
                            # Early safety monitoring
                            # --------------------------------
                            # The full Random Forest + 30-second PERCLOS
                            # pipeline starts after the complete first window
                            # is available.  Prolonged continuous eye closure
                            # can, however, be monitored immediately after
                            # calibration without waiting for that window.
                            if (
                                current_time
                                >= next_early_safety_time
                                and current_time
                                < FULL_SYSTEM_START_TIME
                            ):
                                next_early_safety_time = (
                                    current_time
                                    + OUTPUT_SECONDS
                                )

                                early_safety_triggered = (
                                    active_closure_duration
                                    >= BLINK_DURATION_SAFETY_THRESHOLD
                                )

                                # No Random Forest prediction exists yet,
                                # so this is a direct safety decision rather
                                # than an override of the classifier.
                                safety_override_applied = False

                                if early_safety_triggered:
                                    safety_consecutive_count += 1
                                else:
                                    safety_consecutive_count = 0

                                # The Random Forest is not active yet.
                                rf_consecutive_count = 0

                                # IMPORTANT: the 6-second hold is started only
                                # after the safety path has satisfied its normal
                                # confirmation requirement. This prevents one
                                # brief trigger from using the hold period to
                                # confirm itself.
                                early_safety_confirmed = (
                                    safety_consecutive_count
                                    >= SAFETY_CONFIRMATION_COUNT
                                )

                                if early_safety_confirmed:
                                    safety_alarm_hold_until = max(
                                        safety_alarm_hold_until,
                                        current_time
                                        + SAFETY_COOLDOWN_SECONDS,
                                    )

                                safety_hold_active = (
                                    current_time
                                    < safety_alarm_hold_until
                                )

                                candidate_prediction_text = (
                                    "DROWSY"
                                    if (
                                        early_safety_triggered
                                        or safety_hold_active
                                    )
                                    else "ALERT"
                                )

                                prediction_text = (
                                    "DROWSY"
                                    if (
                                        early_safety_confirmed
                                        or safety_hold_active
                                    )
                                    else "ALERT"
                                )

                                # Log the 20-50 s early-safety period so the
                                # response can be verified independently of
                                # the first full Random Forest prediction.
                                log_writer.writerow(
                                    {
                                        "Time_Sec": float(current_time),
                                        "Stage": "EARLY_SAFETY",
                                        "True_State": TRUE_STATE,
                                        "Raw_Prediction": "",
                                        "Raw_Confidence": "",
                                        "Safety_Rule_Triggered": (
                                            early_safety_triggered
                                        ),
                                        "Safety_Override_Applied": False,
                                        "Active_Closure_Duration": float(
                                            active_closure_duration
                                        ),
                                        "Candidate_Decision": (
                                            candidate_prediction_text
                                        ),
                                        "Safety_Consecutive_Count": (
                                            safety_consecutive_count
                                        ),
                                        "RF_Consecutive_Count": (
                                            rf_consecutive_count
                                        ),
                                        "Final_Decision": prediction_text,
                                        "PERCLOS": "",
                                        "Blink_Duration": "",
                                        "Eye_Velocity": "",
                                        "Relative_Pitch": "",
                                        "Blink_Rate": "",
                                    }
                                )
                                log_file.flush()

                                print(
                                    "EARLY_SAFETY",
                                    f"TIME={current_time:.1f}s",
                                    (
                                        "ACTIVE_CLOSURE="
                                        f"{active_closure_duration:.2f}s"
                                    ),
                                    (
                                        "TRIGGER="
                                        f"{early_safety_triggered}"
                                    ),
                                    (
                                        "CANDIDATE="
                                        f"{candidate_prediction_text}"
                                    ),
                                    (
                                        "SAFETY_COUNT="
                                        f"{safety_consecutive_count}/"
                                        f"{SAFETY_CONFIRMATION_COUNT}"
                                    ),
                                    f"FINAL={prediction_text}",
                                )

                            # --------------------------------
                            # Relative pitch
                            # --------------------------------

                            if np.isfinite(pitch):
                                relative_pitch = (
                                    wrap_angle(
                                        pitch
                                        - neutral_pitch
                                    )
                                )

                                pitch_values.append(
                                    (
                                        current_time,
                                        relative_pitch,
                                    )
                                )

                                remove_old(
                                    pitch_values,
                                    current_time,
                                    PITCH_WINDOW_SECONDS,
                                )

                            # --------------------------------
                            # Valid face time for Blink_Rate
                            # --------------------------------

                            valid_face_values.append(
                                (
                                    current_time,
                                    processed_frame_duration,
                                )
                            )

                            remove_old(
                                valid_face_values,
                                current_time,
                                WINDOW_SECONDS,
                            )

                            # --------------------------------
                            # Normal blink events for rate
                            # --------------------------------

                            if closed_for_blink_rate:
                                if rate_blink_start is None:
                                    rate_blink_start = (
                                        current_time
                                    )

                            elif rate_blink_start is not None:
                                rate_duration = (
                                    current_time
                                    - rate_blink_start
                                )

                                if (
                                    MIN_BLINK_SECONDS
                                    <= rate_duration
                                    <= MAX_NORMAL_BLINK_SECONDS
                                ):
                                    blink_rate_events.append(
                                        (
                                            current_time,
                                            rate_duration,
                                        )
                                    )

                                rate_blink_start = None

                            remove_old(
                                blink_rate_events,
                                current_time,
                                WINDOW_SECONDS,
                            )

                            # --------------------------------
                            # Produce one prediction per second
                            # --------------------------------

                            if (
                                current_time
                                >= next_output_time
                            ):
                                next_output_time = (
                                    current_time
                                    + OUTPUT_SECONDS
                                )

                                if len(closed_values) >= 20:
                                    window_span = (
                                        closed_values[-1][0]
                                        - closed_values[0][0]
                                    )

                                    if (
                                        window_span
                                        >= (
                                            WINDOW_SECONDS
                                            * MIN_WINDOW_FRACTION
                                        )
                                    ):
                                        perclos = (
                                            100.0
                                            * np.mean(
                                                [
                                                    value
                                                    for _, value
                                                    in closed_values
                                                ]
                                            )
                                        )

                                        blink_duration = (
                                            np.mean(
                                                [
                                                    value
                                                    for _, value
                                                    in blink_duration_events
                                                ]
                                            )
                                            if blink_duration_events
                                            else 0.0
                                        )

                                        eye_velocity = (
                                            np.mean(
                                                [
                                                    value
                                                    for _, value
                                                    in velocity_values
                                                ]
                                            )
                                            if velocity_values
                                            else 0.0
                                        )

                                        # Match training extraction: use the
                                        # latest relative-pitch value. The
                                        # 3-second queue is retained to remove
                                        # stale pitch measurements.
                                        relative_pitch = (
                                            pitch_values[-1][1]
                                            if pitch_values
                                            else 0.0
                                        )

                                        valid_face_time = min(
                                            sum(
                                                duration
                                                for _, duration
                                                in valid_face_values
                                            ),
                                            WINDOW_SECONDS,
                                        )

                                        blink_count = len(
                                            blink_rate_events
                                        )

                                        blink_rate = (
                                            blink_count
                                            / valid_face_time
                                            * 60.0
                                            if valid_face_time
                                            >= MIN_VALID_FACE_SECONDS
                                            else np.nan
                                        )

                                        # Match the training pipeline by
                                        # clipping Blink_Duration to [0, 5].
                                        blink_duration = float(
                                            np.clip(
                                                blink_duration,
                                                0.0,
                                                5.0,
                                            )
                                        )

                                        features = np.array(
                                            [
                                                [
                                                    perclos,
                                                    blink_duration,
                                                    eye_velocity,
                                                    relative_pitch,
                                                    blink_rate,
                                                ]
                                            ],
                                            dtype=np.float64,
                                        )

                                        prediction = int(
                                            model.predict(
                                                features
                                            )[0]
                                        )

                                        raw_prediction_text = (
                                            "DROWSY"
                                            if prediction == 10
                                            else "ALERT"
                                        )

                                        prediction_confidence = None

                                        if hasattr(
                                            model,
                                            "predict_proba",
                                        ):
                                            probabilities = (
                                                model.predict_proba(
                                                    features
                                                )[0]
                                            )

                                            classes = list(
                                                model.classes_
                                            )

                                            class_index = (
                                                classes.index(
                                                    prediction
                                                )
                                            )

                                            prediction_confidence = (
                                                float(
                                                    probabilities[
                                                        class_index
                                                    ]
                                                )
                                            )

                                        safety_rule_triggered = (
                                            perclos
                                            >= PERCLOS_SAFETY_THRESHOLD
                                            or blink_duration
                                            >= BLINK_DURATION_SAFETY_THRESHOLD
                                            or active_closure_duration
                                            >= BLINK_DURATION_SAFETY_THRESHOLD
                                        )

                                        # Keep independent confirmation counters.
                                        # Safety evidence is allowed to confirm
                                        # more quickly than RF-only evidence.
                                        if safety_rule_triggered:
                                            safety_consecutive_count += 1
                                        else:
                                            safety_consecutive_count = 0

                                        if raw_prediction_text == "DROWSY":
                                            rf_consecutive_count += 1
                                        else:
                                            rf_consecutive_count = 0

                                        safety_confirmed = (
                                            safety_consecutive_count
                                            >= SAFETY_CONFIRMATION_COUNT
                                        )

                                        # Once the SAFETY path is confirmed,
                                        # keep it active for 6 seconds after the
                                        # most recent confirmed safety decision.
                                        if safety_confirmed:
                                            safety_alarm_hold_until = max(
                                                safety_alarm_hold_until,
                                                current_time
                                                + SAFETY_COOLDOWN_SECONDS,
                                            )

                                        safety_hold_active = (
                                            current_time
                                            < safety_alarm_hold_until
                                        )

                                        safety_override_applied = (
                                            raw_prediction_text == "ALERT"
                                            and (
                                                safety_rule_triggered
                                                or safety_hold_active
                                            )
                                        )

                                        candidate_prediction_text = (
                                            "DROWSY"
                                            if (
                                                raw_prediction_text
                                                == "DROWSY"
                                                or safety_rule_triggered
                                                or safety_hold_active
                                            )
                                            else "ALERT"
                                        )

                                        prediction_text = (
                                            "DROWSY"
                                            if (
                                                safety_confirmed
                                                or safety_hold_active
                                                or rf_consecutive_count
                                                >= RF_CONFIRMATION_COUNT
                                            )
                                            else "ALERT"
                                        )

                                        last_features = {
                                            "PERCLOS": perclos,
                                            "Blink_Duration": (
                                                blink_duration
                                            ),
                                            "Eye_Velocity": (
                                                eye_velocity
                                            ),
                                            "Relative_Pitch": (
                                                relative_pitch
                                            ),
                                            "Blink_Rate": (
                                                blink_rate
                                            ),
                                        }
                                        log_writer.writerow(
                                            {
                                                "Time_Sec": float(
                                                    current_time
                                                ),
                                                "Stage": "FULL_SYSTEM",
                                                "True_State": TRUE_STATE,
                                                "Raw_Prediction": (
                                                    raw_prediction_text
                                                ),
                                                "Raw_Confidence": (
                                                    prediction_confidence
                                                    if prediction_confidence
                                                    is not None
                                                    else ""
                                                ),
                                                "Safety_Rule_Triggered": (
                                                    safety_rule_triggered
                                                ),
                                                "Safety_Override_Applied": (
                                                    safety_override_applied
                                                ),
                                                "Active_Closure_Duration": (
                                                    float(
                                                        active_closure_duration
                                                    )
                                                ),
                                                "Candidate_Decision": (
                                                    candidate_prediction_text
                                                ),
                                                "Safety_Consecutive_Count": (
                                                    safety_consecutive_count
                                                ),
                                                "RF_Consecutive_Count": (
                                                    rf_consecutive_count
                                                ),
                                                "Final_Decision": (
                                                    prediction_text
                                                ),
                                                "PERCLOS": float(perclos),
                                                "Blink_Duration": float(
                                                    blink_duration
                                                ),
                                                "Eye_Velocity": float(
                                                    eye_velocity
                                                ),
                                                "Relative_Pitch": float(
                                                    relative_pitch
                                                ),
                                                "Blink_Rate": float(
                                                    blink_rate
                                                ),
                                            }
                                        )
                                        # Keep the log safe if the program is
                                        # stopped unexpectedly.
                                        log_file.flush()
                                        print(
                                            f"RAW={raw_prediction_text}",
                                            f"CANDIDATE={candidate_prediction_text}",
                                            (
                                                "SAFETY_COUNT="
                                                f"{safety_consecutive_count}/"
                                                f"{SAFETY_CONFIRMATION_COUNT}"
                                            ),
                                            (
                                                "RF_COUNT="
                                                f"{rf_consecutive_count}/"
                                                f"{RF_CONFIRMATION_COUNT}"
                                            ),
                                            f"FINAL={prediction_text}",
                                            f"OVERRIDE={safety_override_applied}",
                                            last_features,
                                        )

            # =================================================
            # DISPLAY
            # =================================================

            if current_time < CALIBRATION_SECONDS:
                remaining = (
                    CALIBRATION_SECONDS
                    - current_time
                )

                display_status = (
                    f"CALIBRATION: {remaining:.1f}s"
                )

                instruction = (
                    "Look forward and blink normally"
                )

            elif current_time < FULL_SYSTEM_START_TIME:
                remaining = (
                    FULL_SYSTEM_START_TIME
                    - current_time
                )

                display_status = (
                    f"COLLECTING WINDOW: {remaining:.1f}s"
                )

                if prediction_text == "DROWSY":
                    instruction = (
                        "DROWSY ALARM CONFIRMING"
                    )
                elif (
                    candidate_prediction_text == "DROWSY"
                ):
                    instruction = (
                        "SAFETY CHECK TRIGGERED | "
                        f"Closure {active_closure_duration:.2f}s | "
                        f"{safety_consecutive_count}/"
                        f"{SAFETY_CONFIRMATION_COUNT}"
                    )
                else:
                    instruction = (
                        "Safety check active | "
                        "Keep your face visible"
                    )

            else:
                display_status = (
                    f"SYSTEM: {prediction_text}"
                )

                instruction = (
                    f"RF: {raw_prediction_text}"
                )

                if prediction_confidence is not None:
                    instruction += (
                        f" ({prediction_confidence * 100:.1f}%)"
                    )

                if safety_override_applied:
                    instruction += " | SAFETY OVERRIDE"

                if (
                    candidate_prediction_text == "DROWSY"
                    and prediction_text != "DROWSY"
                ):
                    if safety_rule_triggered:
                        instruction += (
                            " | SAFETY CONFIRMING "
                            f"{safety_consecutive_count}/"
                            f"{SAFETY_CONFIRMATION_COUNT}"
                        )
                    elif raw_prediction_text == "DROWSY":
                        instruction += (
                            " | RF CONFIRMING "
                            f"{rf_consecutive_count}/"
                            f"{RF_CONFIRMATION_COUNT}"
                        )
                elif prediction_text == "DROWSY":
                    instruction = "DROWSY ALARM CONFIRMING"

            draw_text(
                frame,
                display_status,
                30,
                0.75,
            )

            draw_text(
                frame,
                instruction,
                60,
                0.55,
            )

            face_status = (
                "Face detected"
                if last_face_detected
                else "NO FACE"
            )

            draw_text(
                frame,
                face_status,
                90,
                0.55,
            )

            if last_features is not None:
                draw_text(
                    frame,
                    (
                        "PERCLOS: "
                        f"{last_features['PERCLOS']:.2f}"
                    ),
                    125,
                    0.5,
                )

                draw_text(
                    frame,
                    (
                        "Blink duration: "
                        f"{last_features['Blink_Duration']:.3f}"
                    ),
                    150,
                    0.5,
                )

                draw_text(
                    frame,
                    (
                        "Eye velocity: "
                        f"{last_features['Eye_Velocity']:.3f}"
                    ),
                    175,
                    0.5,
                )

                draw_text(
                    frame,
                    (
                        "Relative pitch: "
                        f"{last_features['Relative_Pitch']:.2f}"
                    ),
                    200,
                    0.5,
                )

                blink_rate_value = last_features[
                    "Blink_Rate"
                ]

                blink_rate_text = (
                    f"{blink_rate_value:.2f}"
                    if np.isfinite(blink_rate_value)
                    else "Unavailable"
                )

                draw_text(
                    frame,
                    (
                        "Blink rate: "
                        f"{blink_rate_text}"
                    ),
                    225,
                    0.5,
                )

            if current_time >= CALIBRATION_SECONDS:
                draw_text(
                    frame,
                    (
                        "Active eye closure: "
                        f"{active_closure_duration:.2f}s"
                    ),
                    255,
                    0.5,
                )

            cv2.imshow(
                "Live Driver Drowsiness Test",
                frame,
            )

            if (
                cv2.waitKey(1) & 0xFF
                == ord("q")
            ):
                break

finally:
    if log_file is not None:
        log_file.close()

    camera.release()
    cv2.destroyAllWindows()

print("Live drowsiness test finished.")
print(f"Log saved to: {LOG_PATH.resolve()}") 