"""
Face Mask Detection - Training Script
Uses MobileNetV2 transfer learning for binary classification.
Dataset: https://www.kaggle.com/datasets/omkargurav/face-mask-dataset
"""

import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt

import tensorflow as tf
from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.layers import Dense, GlobalAveragePooling2D, Dropout
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam

# ── Configuration ──────────────────────────────────────────────────────────────

IMG_SIZE     = 224        # MobileNetV2 expects 224x224
BATCH_SIZE   = 32
EPOCHS       = 20
LEARNING_RATE = 1e-4
DATA_DIR     = "data"     # should contain with_mask/ and without_mask/ subdirs
MODEL_PATH   = "mask_detector.h5"

# ── Argument Parsing ────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Train Face Mask Detector")
    parser.add_argument("--data",    type=str, default=DATA_DIR,   help="Path to dataset directory")
    parser.add_argument("--epochs",  type=int, default=EPOCHS,     help="Number of training epochs")
    parser.add_argument("--batch",   type=int, default=BATCH_SIZE, help="Batch size")
    parser.add_argument("--output",  type=str, default=MODEL_PATH, help="Output model file (.h5)")
    return parser.parse_args()

# ── Data Pipeline ───────────────────────────────────────────────────────────────

def build_generators(data_dir, img_size, batch_size):
    """Create train/validation ImageDataGenerators with augmentation."""

    train_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=0.2,
        rotation_range=20,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        fill_mode="nearest",
    )

    val_datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        validation_split=0.2,
    )

    train_gen = train_datagen.flow_from_directory(
        data_dir,
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode="binary",
        subset="training",
        shuffle=True,
        seed=42,
    )

    val_gen = val_datagen.flow_from_directory(
        data_dir,
        target_size=(img_size, img_size),
        batch_size=batch_size,
        class_mode="binary",
        subset="validation",
        shuffle=False,
        seed=42,
    )

    return train_gen, val_gen

# ── Model ───────────────────────────────────────────────────────────────────────

def build_model(img_size, learning_rate):
    """
    MobileNetV2 base (pretrained on ImageNet) + custom classification head.
    Base layers are frozen initially; fine-tuning unfreezes the top layers.
    """

    base_model = MobileNetV2(
        input_shape=(img_size, img_size, 3),
        include_top=False,
        weights="imagenet",
    )

    # Freeze the base model
    base_model.trainable = False

    # Custom head
    x = base_model.output
    x = GlobalAveragePooling2D()(x)
    x = Dense(128, activation="relu")(x)
    x = Dropout(0.3)(x)
    output = Dense(1, activation="sigmoid")(x)

    model = Model(inputs=base_model.input, outputs=output)

    model.compile(
        optimizer=Adam(learning_rate=learning_rate),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    return model, base_model

# ── Training ────────────────────────────────────────────────────────────────────

def train(model, train_gen, val_gen, epochs, output_path):
    """Train with callbacks for checkpointing, early stopping, and LR reduction."""

    callbacks = [
        ModelCheckpoint(
            output_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-7,
            verbose=1,
        ),
    ]

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs,
        callbacks=callbacks,
    )

    return history

# ── Fine-tuning ─────────────────────────────────────────────────────────────────

def fine_tune(model, base_model, train_gen, val_gen, epochs, output_path):
    """Unfreeze top 30 layers of MobileNetV2 for fine-tuning."""

    print("\n[INFO] Starting fine-tuning phase...")

    # Unfreeze top 30 layers
    for layer in base_model.layers[-30:]:
        layer.trainable = True

    model.compile(
        optimizer=Adam(learning_rate=1e-5),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    callbacks = [
        ModelCheckpoint(
            output_path,
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    ft_history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs // 2,
        callbacks=callbacks,
    )

    return ft_history

# ── Plot Results ────────────────────────────────────────────────────────────────

def plot_history(history, ft_history=None):
    """Save training curves to training_results.png."""

    acc     = history.history["accuracy"]
    val_acc = history.history["val_accuracy"]
    loss    = history.history["loss"]
    val_loss= history.history["val_loss"]

    if ft_history:
        acc     += ft_history.history["accuracy"]
        val_acc += ft_history.history["val_accuracy"]
        loss    += ft_history.history["loss"]
        val_loss+= ft_history.history["val_loss"]

    epochs_range = range(len(acc))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(epochs_range, acc,     label="Train Accuracy")
    axes[0].plot(epochs_range, val_acc, label="Val Accuracy")
    axes[0].set_title("Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(epochs_range, loss,     label="Train Loss")
    axes[1].plot(epochs_range, val_loss, label="Val Loss")
    axes[1].set_title("Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True)

    plt.tight_layout()
    plt.savefig("training_results.png", dpi=150)
    print("[INFO] Training curves saved to training_results.png")

# ── Main ────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # Validate dataset directory
    if not os.path.isdir(args.data):
        print(f"[ERROR] Dataset directory '{args.data}' not found.")
        print("  Please download the dataset and place it at:", args.data)
        print("  Expected structure:")
        print("    data/")
        print("    ├── with_mask/")
        print("    └── without_mask/")
        sys.exit(1)

    print(f"[INFO] TensorFlow version: {tf.__version__}")
    print(f"[INFO] GPUs available: {len(tf.config.list_physical_devices('GPU'))}")
    print(f"[INFO] Data directory: {args.data}")
    print(f"[INFO] Epochs: {args.epochs}")
    print(f"[INFO] Batch size: {args.batch}")

    # Build data generators
    train_gen, val_gen = build_generators(args.data, IMG_SIZE, args.batch)
    print(f"\n[INFO] Classes: {train_gen.class_indices}")
    print(f"[INFO] Training samples  : {train_gen.samples}")
    print(f"[INFO] Validation samples: {val_gen.samples}")

    # Build model
    model, base_model = build_model(IMG_SIZE, LEARNING_RATE)
    model.summary()

    # Phase 1: Train head only
    print("\n[INFO] Phase 1: Training classification head...")
    history = train(model, train_gen, val_gen, args.epochs, args.output)

    # Phase 2: Fine-tune top layers
    ft_history = fine_tune(model, base_model, train_gen, val_gen, args.epochs, args.output)

    # Final evaluation
    print("\n[INFO] Evaluating on validation set...")
    val_gen.reset()
    loss, acc = model.evaluate(val_gen)
    print(f"[RESULT] Validation Accuracy: {acc * 100:.2f}%")
    print(f"[RESULT] Validation Loss    : {loss:.4f}")
    print(f"[INFO] Best model saved to: {args.output}")

    # Save training curves
    plot_history(history, ft_history)


if __name__ == "__main__":
    main()
