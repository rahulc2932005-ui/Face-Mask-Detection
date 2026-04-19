import argparse
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from mask_utils import load_class_names, load_trained_model, predict_face, to_display_label

DATASET_DIR = Path("dataset")
REPORTS_DIR = Path("reports")


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate the mask classifier on the dataset.")
    parser.add_argument("--dataset", type=Path, default=DATASET_DIR, help="Dataset root folder.")
    parser.add_argument("--reports-dir", type=Path, default=REPORTS_DIR, help="Directory for evaluation outputs.")
    return parser.parse_args()


def iter_images(folder):
    for pattern in ("*.jpg", "*.jpeg", "*.png"):
        yield from folder.glob(pattern)


def expected_label_from_folder(folder_name):
    return "Mask" if folder_name.lower() == "with_mask" else "No Mask"


def compute_binary_metrics(confusion, positive_index=0):
    tp = int(confusion[positive_index, positive_index])
    fn = int(confusion[positive_index, 1 - positive_index])
    fp = int(confusion[1 - positive_index, positive_index])
    tn = int(confusion[1 - positive_index, 1 - positive_index])

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "specificity": specificity,
    }


def save_confusion_matrix(confusion, labels, output_path):
    plt.figure(figsize=(5, 4))
    plt.imshow(confusion, interpolation="nearest", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(len(labels))
    plt.xticks(tick_marks, labels)
    plt.yticks(tick_marks, labels)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    threshold = confusion.max() / 2 if confusion.max() > 0 else 0
    for row in range(confusion.shape[0]):
        for col in range(confusion.shape[1]):
            color = "white" if confusion[row, col] > threshold else "black"
            plt.text(col, row, str(confusion[row, col]), ha="center", va="center", color=color)

    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()


def main():
    args = parse_args()
    if not args.dataset.exists():
        raise FileNotFoundError(f"Dataset directory not found: {args.dataset}")

    model = load_trained_model()
    class_names = load_class_names()
    labels = ["Mask", "No Mask"]
    label_to_index = {label: index for index, label in enumerate(labels)}

    predictions = []
    confusion = np.zeros((2, 2), dtype=int)
    class_results = {}

    for class_dir in sorted(path for path in args.dataset.iterdir() if path.is_dir()):
        expected_label = expected_label_from_folder(class_dir.name)
        class_total = 0
        class_correct = 0

        for image_path in iter_images(class_dir):
            image = cv2.imread(str(image_path))
            if image is None:
                continue

            result = predict_face(model, class_names, image)
            predicted_label = to_display_label(result["raw_label"])

            class_total += 1
            if predicted_label == expected_label:
                class_correct += 1

            confusion[label_to_index[expected_label], label_to_index[predicted_label]] += 1
            predictions.append(
                {
                    "path": str(image_path),
                    "expected": expected_label,
                    "predicted": predicted_label,
                    "confidence": result["confidence"],
                    "raw_class": result["raw_label"],
                }
            )

        accuracy = (class_correct / class_total) if class_total else 0.0
        class_results[class_dir.name] = {
            "correct": class_correct,
            "total": class_total,
            "accuracy": accuracy,
        }

    total = int(confusion.sum())
    correct = int(np.trace(confusion))
    overall_accuracy = (correct / total) if total else 0.0
    mask_metrics = compute_binary_metrics(confusion, positive_index=0)
    no_mask_metrics = compute_binary_metrics(confusion, positive_index=1)

    args.reports_dir.mkdir(parents=True, exist_ok=True)
    confusion_path = args.reports_dir / "confusion_matrix.png"
    metrics_path = args.reports_dir / "evaluation_metrics.json"
    predictions_path = args.reports_dir / "evaluation_predictions.json"
    save_confusion_matrix(confusion, labels, confusion_path)

    metrics = {
        "overall": {
            "correct": correct,
            "total": total,
            "accuracy": overall_accuracy,
        },
        "class_results": class_results,
        "mask_metrics": mask_metrics,
        "no_mask_metrics": no_mask_metrics,
        "confusion_matrix": confusion.tolist(),
        "labels": labels,
    }

    with metrics_path.open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    with predictions_path.open("w", encoding="utf-8") as file:
        json.dump(predictions, file, indent=2)

    for class_name, result in class_results.items():
        print(
            f"{class_name}: {result['correct']}/{result['total']} correct "
            f"({result['accuracy'] * 100:.2f}%)"
        )
    print(f"Overall: {correct}/{total} correct ({overall_accuracy * 100:.2f}%)")
    print(f"Confusion matrix saved to {confusion_path}")
    print(f"Metrics saved to {metrics_path}")
    print(f"Predictions saved to {predictions_path}")


if __name__ == "__main__":
    main()
