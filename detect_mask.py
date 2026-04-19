import argparse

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
    parser = argparse.ArgumentParser(description="Run real-time face mask detection from webcam.")
    parser.add_argument("--camera-index", type=int, default=0, help="Webcam index.")
    parser.add_argument("--detector-threshold", type=float, default=0.45, help="Face detector confidence threshold.")
    parser.add_argument("--padding", type=float, default=0.18, help="Face crop padding ratio.")
    parser.add_argument("--disable-fallback", action="store_true", help="Disable center-crop estimate when no face is found.")
    parser.add_argument("--mirror", action="store_true", help="Mirror the webcam preview.")
    return parser.parse_args()


def main():
    args = parse_args()
    print("Starting Face Mask Detection")

    model = load_trained_model()
    class_names = load_class_names()
    face_net = load_face_detector()
    face_cascades = load_face_cascades()

    cap = cv2.VideoCapture(args.camera_index)
    if not cap.isOpened():
        raise RuntimeError("Camera not working")

    print("Camera opened successfully")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if args.mirror:
            frame = cv2.flip(frame, 1)

        faces = detect_faces(
            frame,
            face_net=face_net,
            face_cascades=face_cascades,
            detector_threshold=args.detector_threshold,
        )

        regions_to_check = []
        if faces:
            for face_box in faces:
                regions_to_check.append((expand_box(face_box, frame.shape, padding_ratio=args.padding), False))
        elif not args.disable_fallback:
            regions_to_check.append((center_fallback_box(frame.shape), True))

        for box, is_fallback in regions_to_check:
            x1, y1, x2, y2 = box
            face = frame[y1:y2, x1:x2]
            if face.size == 0:
                continue

            result = predict_face(model, class_names, face)
            draw_prediction(frame, box, result, estimated=is_fallback)

        if not faces and not args.disable_fallback:
            cv2.putText(
                frame,
                "Face detector fallback active",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 180, 255),
                2,
            )

        cv2.imshow("Face Mask Detection", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
