import json
from pathlib import Path

import cv2
import numpy as np
from tensorflow.keras.models import load_model

MODEL_DIR = Path("model")
MODEL_PATH = MODEL_DIR / "mask_detector.keras"
LEGACY_MODEL_PATH = MODEL_DIR / "mask_detector.h5"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"
TRAINING_METADATA_PATH = MODEL_DIR / "training_metadata.json"
FACE_DETECTOR_DIR = MODEL_DIR / "face_detector"
FACE_DNN_PROTOTXT = FACE_DETECTOR_DIR / "deploy.prototxt"
FACE_DNN_WEIGHTS = FACE_DETECTOR_DIR / "res10_300x300_ssd_iter_140000_fp16.caffemodel"
DEFAULT_IMAGE_SIZE = 224
FACE_CASCADE_PATHS = [
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml",
    cv2.data.haarcascades + "haarcascade_frontalface_alt.xml",
    cv2.data.haarcascades + "haarcascade_frontalface_alt2.xml",
    cv2.data.haarcascades + "haarcascade_profileface.xml",
]


def load_json(path, default=None):
    if path.exists():
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    return default


def load_training_metadata():
    return load_json(TRAINING_METADATA_PATH, default={}) or {}


def load_class_names():
    return load_json(CLASS_NAMES_PATH, default=["with_mask", "without_mask"])


def get_image_size():
    metadata = load_training_metadata()
    return int(metadata.get("image_size", DEFAULT_IMAGE_SIZE))


def to_display_label(raw_label):
    normalized = raw_label.strip().lower().replace("-", "_").replace(" ", "_")
    if normalized in {"with_mask", "mask", "masked"}:
        return "Mask"
    if normalized in {"without_mask", "no_mask", "withoutmask", "unmasked"}:
        return "No Mask"
    return raw_label


def load_trained_model():
    if MODEL_PATH.exists():
        return load_model(MODEL_PATH)
    if LEGACY_MODEL_PATH.exists():
        return load_model(LEGACY_MODEL_PATH)
    raise FileNotFoundError("No trained model found in the model directory.")


def load_face_cascades():
    cascades = []
    for path in FACE_CASCADE_PATHS:
        cascade = cv2.CascadeClassifier(path)
        if not cascade.empty():
            cascades.append(cascade)
    return cascades


def load_face_detector():
    if FACE_DNN_PROTOTXT.exists() and FACE_DNN_WEIGHTS.exists():
        return cv2.dnn.readNetFromCaffe(str(FACE_DNN_PROTOTXT), str(FACE_DNN_WEIGHTS))
    return None


def intersection_over_union(box_a, box_b):
    ax, ay, aw, ah = box_a
    bx, by, bw, bh = box_b

    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)

    inter_w = max(0, x2 - x1)
    inter_h = max(0, y2 - y1)
    intersection = inter_w * inter_h
    union = (aw * ah) + (bw * bh) - intersection
    if union <= 0:
        return 0.0
    return intersection / union


def deduplicate_boxes(detections, threshold=0.35):
    unique = []
    for candidate in sorted(detections, key=lambda item: item[2] * item[3], reverse=True):
        if all(intersection_over_union(candidate, chosen) <= threshold for chosen in unique):
            unique.append(candidate)
    return unique


def detect_faces_dnn(frame, face_net, confidence_threshold=0.45):
    if face_net is None:
        return []

    height, width = frame.shape[:2]
    blob = cv2.dnn.blobFromImage(
        cv2.resize(frame, (300, 300)),
        1.0,
        (300, 300),
        (104.0, 177.0, 123.0),
    )
    face_net.setInput(blob)
    detections = face_net.forward()

    boxes = []
    for index in range(detections.shape[2]):
        confidence = float(detections[0, 0, index, 2])
        if confidence < confidence_threshold:
            continue

        box = detections[0, 0, index, 3:7] * np.array([width, height, width, height])
        x1, y1, x2, y2 = box.astype("int")
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(width, x2)
        y2 = min(height, y2)
        if x2 > x1 and y2 > y1:
            boxes.append((x1, y1, x2 - x1, y2 - y1))

    return deduplicate_boxes(boxes, threshold=0.3)


def detect_faces_cascade(frame, face_cascades):
    if not face_cascades:
        return []

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)
    detections = []

    for cascade in face_cascades:
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(30, 30))
        for (x, y, w, h) in faces:
            detections.append((int(x), int(y), int(w), int(h)))

    return deduplicate_boxes(detections)


def detect_faces(frame, face_net=None, face_cascades=None, detector_threshold=0.45):
    dnn_boxes = detect_faces_dnn(frame, face_net=face_net, confidence_threshold=detector_threshold)
    if dnn_boxes:
        return dnn_boxes
    return detect_faces_cascade(frame, face_cascades)


def expand_box(box, frame_shape, padding_ratio=0.18):
    x, y, w, h = box
    pad_w = int(w * padding_ratio)
    pad_h = int(h * padding_ratio)
    x1 = max(0, x - pad_w)
    y1 = max(0, y - pad_h)
    x2 = min(frame_shape[1], x + w + pad_w)
    y2 = min(frame_shape[0], y + h + pad_h)
    return x1, y1, x2, y2


def center_fallback_box(frame_shape, width_ratio=0.55, height_ratio=0.75):
    frame_height, frame_width = frame_shape[:2]
    crop_width = int(frame_width * width_ratio)
    crop_height = int(frame_height * height_ratio)
    x1 = max(0, (frame_width - crop_width) // 2)
    y1 = max(0, (frame_height - crop_height) // 2)
    x2 = min(frame_width, x1 + crop_width)
    y2 = min(frame_height, y1 + crop_height)
    return x1, y1, x2, y2


def prepare_face(face_bgr, image_size=None):
    target_size = image_size or get_image_size()
    face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    face_resized = cv2.resize(face_rgb, (target_size, target_size))
    return np.expand_dims(face_resized.astype("float32"), axis=0)


def predict_face(model, class_names, face_bgr, image_size=None):
    prediction = model.predict(prepare_face(face_bgr, image_size=image_size), verbose=0)[0]
    class_id = int(np.argmax(prediction))
    confidence = float(prediction[class_id]) * 100.0
    raw_label = class_names[class_id]
    return {
        "raw_label": raw_label,
        "label": to_display_label(raw_label),
        "confidence": confidence,
        "scores": prediction.tolist(),
    }


def draw_prediction(frame, box, result, estimated=False):
    x1, y1, x2, y2 = box
    label = result["label"]
    confidence = result["confidence"]
    color = (0, 200, 0) if label == "Mask" else (0, 0, 255)
    thickness = 1 if estimated else 2
    text = f"{'Estimate' if estimated else label}: {confidence:.1f}%"
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    cv2.putText(
        frame,
        text,
        (x1, max(y1 - 10, 20)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2,
    )
    return frame
