import argparse
import json
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0

DATASET_DIR = Path("dataset")
MODEL_DIR = Path("model")
MODEL_PATH = MODEL_DIR / "mask_detector.keras"
LEGACY_MODEL_PATH = MODEL_DIR / "mask_detector.h5"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"
TRAINING_HISTORY_PATH = MODEL_DIR / "training_history.json"
TRAINING_METADATA_PATH = MODEL_DIR / "training_metadata.json"
PLOT_PATH = MODEL_DIR / "training_plot.png"


def parse_args():
    parser = argparse.ArgumentParser(description="Train the face mask detection model.")
    parser.add_argument("--dataset", type=Path, default=DATASET_DIR, help="Dataset root folder.")
    parser.add_argument("--img-size", type=int, default=224, help="Input image size.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size.")
    parser.add_argument("--epochs-head", type=int, default=10, help="Epochs for training the classifier head.")
    parser.add_argument("--epochs-fine-tune", type=int, default=10, help="Epochs for fine-tuning the backbone.")
    parser.add_argument("--learning-rate-head", type=float, default=1e-3, help="Initial learning rate.")
    parser.add_argument("--learning-rate-fine-tune", type=float, default=1e-5, help="Fine-tuning learning rate.")
    parser.add_argument("--validation-split", type=float, default=0.2, help="Validation split.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--fine-tune-layers",
        type=int,
        default=30,
        help="Number of EfficientNet layers to unfreeze during fine-tuning.",
    )
    return parser.parse_args()


def build_datasets(dataset_dir, image_size, batch_size, validation_split, seed):
    train_ds = keras.utils.image_dataset_from_directory(
        dataset_dir,
        validation_split=validation_split,
        subset="training",
        seed=seed,
        image_size=(image_size, image_size),
        batch_size=batch_size,
        label_mode="categorical",
    )

    val_ds = keras.utils.image_dataset_from_directory(
        dataset_dir,
        validation_split=validation_split,
        subset="validation",
        seed=seed,
        image_size=(image_size, image_size),
        batch_size=batch_size,
        label_mode="categorical",
    )

    class_names = train_ds.class_names
    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000, seed=seed).prefetch(autotune)
    val_ds = val_ds.cache().prefetch(autotune)
    return train_ds, val_ds, class_names


def build_model(image_size, num_classes):
    data_augmentation = keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.08),
            layers.RandomZoom(0.15),
            layers.RandomContrast(0.1),
            layers.RandomBrightness(0.1),
        ],
        name="data_augmentation",
    )

    inputs = keras.Input(shape=(image_size, image_size, 3))
    x = data_augmentation(inputs)
    base_model = EfficientNetB0(include_top=False, weights="imagenet", input_tensor=x)
    base_model.trainable = False

    x = base_model.output
    x = layers.GlobalAveragePooling2D(name="avg_pool")(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dropout(0.35)(x)
    outputs = layers.Dense(num_classes, activation="softmax", name="predictions")(x)
    model = keras.Model(inputs, outputs, name="mask_detector")
    return model, base_model


def compile_model(model, learning_rate):
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=learning_rate),
        loss="categorical_crossentropy",
        metrics=[
            "accuracy",
            keras.metrics.Precision(name="precision"),
            keras.metrics.Recall(name="recall"),
            keras.metrics.AUC(name="auc"),
        ],
    )


def merge_histories(*histories):
    merged = {}
    for history in histories:
        for key, values in history.history.items():
            merged.setdefault(key, []).extend(values)
    return merged


def plot_history(history):
    metrics = [
        ("accuracy", "Accuracy"),
        ("loss", "Loss"),
        ("precision", "Precision"),
        ("recall", "Recall"),
    ]

    plt.figure(figsize=(12, 8))
    for index, (metric, title) in enumerate(metrics, start=1):
        plt.subplot(2, 2, index)
        plt.plot(history.get(metric, []), label=f"Train {title}")
        plt.plot(history.get(f"val_{metric}", []), label=f"Val {title}")
        plt.title(title)
        plt.xlabel("Epoch")
        plt.legend()

    plt.tight_layout()
    plt.savefig(PLOT_PATH)
    plt.close()


def save_training_artifacts(class_names, history, args):
    MODEL_DIR.mkdir(exist_ok=True)

    with CLASS_NAMES_PATH.open("w", encoding="utf-8") as file:
        json.dump(class_names, file, indent=2)

    with TRAINING_HISTORY_PATH.open("w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)

    metadata = {
        "created_at": datetime.now().isoformat(),
        "dataset": str(args.dataset),
        "image_size": args.img_size,
        "batch_size": args.batch_size,
        "epochs_head": args.epochs_head,
        "epochs_fine_tune": args.epochs_fine_tune,
        "learning_rate_head": args.learning_rate_head,
        "learning_rate_fine_tune": args.learning_rate_fine_tune,
        "validation_split": args.validation_split,
        "seed": args.seed,
        "fine_tune_layers": args.fine_tune_layers,
        "class_names": class_names,
        "best_val_accuracy": max(history.get("val_accuracy", [0.0])),
        "best_val_loss": min(history.get("val_loss", [0.0])),
    }
    with TRAINING_METADATA_PATH.open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    plot_history(history)


def main():
    args = parse_args()
    if not args.dataset.exists():
        raise FileNotFoundError(f"Dataset directory not found: {args.dataset}")

    print("Starting training using EfficientNetB0")
    tf.random.set_seed(args.seed)
    MODEL_DIR.mkdir(exist_ok=True)

    train_ds, val_ds, class_names = build_datasets(
        dataset_dir=args.dataset,
        image_size=args.img_size,
        batch_size=args.batch_size,
        validation_split=args.validation_split,
        seed=args.seed,
    )
    model, base_model = build_model(args.img_size, len(class_names))

    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.2, patience=2, min_lr=1e-7, verbose=1),
        keras.callbacks.ModelCheckpoint(MODEL_PATH, monitor="val_accuracy", save_best_only=True, verbose=1),
    ]

    compile_model(model, args.learning_rate_head)
    print("Training classifier head...")
    head_history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs_head,
        callbacks=callbacks,
    )

    if args.epochs_fine_tune > 0 and args.fine_tune_layers > 0:
        base_model.trainable = True
        for layer in base_model.layers[:-args.fine_tune_layers]:
            layer.trainable = False

        compile_model(model, args.learning_rate_fine_tune)
        print("Fine-tuning top EfficientNet layers...")
        fine_tune_history = model.fit(
            train_ds,
            validation_data=val_ds,
            initial_epoch=len(head_history.history["loss"]),
            epochs=args.epochs_head + args.epochs_fine_tune,
            callbacks=callbacks,
        )
    else:
        fine_tune_history = keras.callbacks.History()
        fine_tune_history.history = {}

    merged_history = merge_histories(head_history, fine_tune_history)

    model.save(MODEL_PATH)
    legacy_h5_saved = True
    try:
        model.save(LEGACY_MODEL_PATH)
    except Exception as exc:
        legacy_h5_saved = False
        print(f"Skipping legacy H5 export: {exc}")
    save_training_artifacts(class_names, merged_history, args)

    print(f"Training complete. Best model saved to {MODEL_PATH}")
    if legacy_h5_saved:
        print(f"Legacy H5 model also saved to {LEGACY_MODEL_PATH}")
    else:
        print("Legacy H5 export was skipped. The .keras model is the primary saved model.")
    print(f"Class names saved to {CLASS_NAMES_PATH}")
    print(f"History saved to {TRAINING_HISTORY_PATH}")
    print(f"Metadata saved to {TRAINING_METADATA_PATH}")
    print(f"Training plot saved to {PLOT_PATH}")


if __name__ == "__main__":
    main()
