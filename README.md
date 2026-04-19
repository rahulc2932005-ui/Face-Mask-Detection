# Face Mask Detection

This project is now a fuller mask-detection pipeline with:

- `EfficientNetB0` transfer learning and fine-tuning
- OpenCV DNN face detection for better masked-face support
- webcam, image, and video inference scripts
- saved training history and metadata
- dataset evaluation with confusion matrix and JSON reports

## Project Files

- `train_model.py`: train or fine-tune the classifier
- `detect_mask.py`: run real-time webcam prediction
- `predict_image.py`: predict on a single image and optionally save an annotated result
- `predict_video.py`: predict on a video and save an annotated output file
- `evaluate_model.py`: generate evaluation reports from the dataset
- `mask_utils.py`: shared helpers for model loading, face detection, drawing, and prediction

## Install

```bash
pip install -r requirements.txt
```

## Dataset Layout

```text
dataset/
  with_mask/
  without_mask/
```

## Train

Basic training:

```bash
python train_model.py
```

Custom training example:

```bash
python train_model.py --img-size 224 --batch-size 32 --epochs-head 10 --epochs-fine-tune 10
```

Training outputs saved to `model/`:

- `mask_detector.keras`
- `mask_detector.h5`
- `class_names.json`
- `training_history.json`
- `training_metadata.json`
- `training_plot.png`

## Evaluate

```bash
python evaluate_model.py
```

Evaluation outputs saved to `reports/`:

- `confusion_matrix.png`
- `evaluation_metrics.json`
- `evaluation_predictions.json`

## Webcam Detection

```bash
python detect_mask.py
```

Useful options:

```bash
python detect_mask.py --mirror
python detect_mask.py --camera-index 1
python detect_mask.py --detector-threshold 0.35
python detect_mask.py --disable-fallback
```

Press `q` to close the webcam window.

## Predict One Image

```bash
python predict_image.py dataset/with_mask/0-with-mask.jpg
```

Save an annotated output:

```bash
python predict_image.py dataset/with_mask/0-with-mask.jpg --output outputs/mask_result.jpg
```

## Predict A Video

```bash
python predict_video.py input.mp4 --output outputs/annotated_video.mp4
```

## Notes

- If live webcam accuracy looks worse than dataset accuracy, the bottleneck is usually face detection or lighting, not the classifier.
- If masked faces are still missed on webcam, try `--detector-threshold 0.35`.
- Re-run training after changing the dataset so metadata and class names stay aligned with the saved model.
