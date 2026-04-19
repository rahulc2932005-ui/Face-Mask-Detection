import argparse
from pathlib import Path

import cv2

from mask_utils import (
    center_fallback_box,
    detect_faces,
    draw_prediction,
    expand_box,
    load_class_names,
    load_face_cascades,
    load_face_detector,
    load_trained_model,
    predict_face,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Predict mask usage from a single image.")
    parser.add_argument("image_path", type=Path, help="Input image path.")
    parser.add_argument("--output", type=Path, default=None, help="Optional annotated output image path.")
    parser.add_argument("--detector-threshold", type=float, default=0.45, help="Face detector confidence threshold.")
    parser.add_argument("--padding", type=float, default=0.18, help="Face crop padding ratio.")
    parser.add_argument("--disable-fallback", action="store_true", help="Disable center-crop estimate when no face is found.")
    return parser.parse_args()


def main():
    args = parse_args()
    if not args.image_path.exists():
        raise FileNotFoundError(f"Image not found: {args.image_path}")

    frame = cv2.imread(str(args.image_path))
    if frame is None:
        raise ValueError(f"Could not read image: {args.image_path}")

    model = load_trained_model()
    class_names = load_class_names()
    face_net = load_face_detector()
    face_cascades = load_face_cascades()
    faces = detect_faces(
        frame,
        face_net=face_net,
        face_cascades=face_cascades,
        detector_threshold=args.detector_threshold,
    )

    annotated = frame.copy()
    regions = []
    if faces:
        for face_box in faces:
            regions.append((expand_box(face_box, frame.shape, padding_ratio=args.padding), False))
    elif not args.disable_fallback:
        regions.append((center_fallback_box(frame.shape), True))

    if not regions:
        print("No face detected in image.")
        return

    for index, (box, estimated) in enumerate(regions, start=1):
        x1, y1, x2, y2 = box
        face = frame[y1:y2, x1:x2]
        if face.size == 0:
            continue

        result = predict_face(model, class_names, face)
        draw_prediction(annotated, box, result, estimated=estimated)
        print(
            f"Face {index}: {result['label']} "
            f"({result['confidence']:.2f}%) "
            f"[raw class: {result['raw_label']}]"
        )

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.output), annotated)
        print(f"Annotated image saved to {args.output}")


if __name__ == "__main__":
    main()
