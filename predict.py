"""
Face Mask Detection - Prediction Script
Run inference on a single image or a directory of images.

Usage:
  python predict.py --image path/to/image.jpg
  python predict.py --dir path/to/folder/
  python predict.py --image photo.jpg --model custom_model.h5
"""

import os
import sys
import argparse
import numpy as np
from pathlib import Path

import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import load_img, img_to_array

# ── Configuration ──────────────────────────────────────────────────────────────

IMG_SIZE       = 224
MODEL_PATH     = "mask_detector.h5"
THRESHOLD      = 0.5
SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

LABELS = {
    0: ("With Mask",    "SAFE"),
    1: ("Without Mask", "ALERT"),
}

# ── Argument Parsing ────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(
        description="Face Mask Detection — Predict on image(s)",
        formatter_class=argparse.RawTextHelpFormatter,
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--image", type=str, help="Path to a single image file")
    group.add_argument("--dir",   type=str, help="Path to a directory of images")

    parser.add_argument(
        "--model",
        type=str,
        default=MODEL_PATH,
        help=f"Path to trained model file (default: {MODEL_PATH})",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=THRESHOLD,
        help=f"Classification threshold (default: {THRESHOLD})",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save prediction results to results.txt",
    )
    return parser.parse_args()

# ── Preprocessing ───────────────────────────────────────────────────────────────

def preprocess_image(image_path: str, img_size: int) -> np.ndarray:
    """Load and preprocess a single image for model inference."""
    img = load_img(image_path, target_size=(img_size, img_size))
    arr = img_to_array(img) / 255.0   # normalize to [0, 1]
    return np.expand_dims(arr, axis=0)  # add batch dimension

# ── Prediction ──────────────────────────────────────────────────────────────────

def predict_single(model, image_path: str, threshold: float) -> dict:
    """Predict mask/no-mask for a single image. Returns a result dict."""
    try:
        tensor = preprocess_image(image_path, IMG_SIZE)
        prob   = float(model.predict(tensor, verbose=0)[0][0])

        # Model outputs sigmoid: 0 = with_mask, 1 = without_mask
        # (depends on class_indices from training; adjust if needed)
        label_idx = 1 if prob >= threshold else 0
        label, status = LABELS[label_idx]
        confidence = prob if label_idx == 1 else (1.0 - prob)

        return {
            "file"      : os.path.basename(image_path),
            "label"     : label,
            "status"    : status,
            "confidence": confidence,
            "raw_prob"  : prob,
            "error"     : None,
        }
    except Exception as e:
        return {
            "file"      : os.path.basename(image_path),
            "label"     : "ERROR",
            "status"    : "ERROR",
            "confidence": 0.0,
            "raw_prob"  : 0.0,
            "error"     : str(e),
        }

def predict_directory(model, dir_path: str, threshold: float) -> list:
    """Run prediction on all supported images in a directory."""
    image_paths = [
        str(p)
        for p in Path(dir_path).iterdir()
        if p.suffix.lower() in SUPPORTED_EXTS
    ]

    if not image_paths:
        print(f"[WARN] No supported images found in: {dir_path}")
        print(f"       Supported formats: {', '.join(SUPPORTED_EXTS)}")
        return []

    image_paths.sort()
    results = []
    for path in image_paths:
        result = predict_single(model, path, threshold)
        results.append(result)
        print_result(result)

    return results

# ── Display ─────────────────────────────────────────────────────────────────────

def print_result(result: dict):
    """Pretty-print a single prediction result."""
    if result["error"]:
        print(f"  [ERROR]  {result['file']}: {result['error']}")
        return

    icon  = "✅" if result["status"] == "SAFE" else "❌"
    conf  = result["confidence"] * 100

    print(f"  {icon}  {result['file']:<40}  {result['label']:<15}  Confidence: {conf:.1f}%")

def print_summary(results: list):
    """Print summary statistics for directory prediction."""
    if not results:
        return

    valid   = [r for r in results if not r["error"]]
    masked  = sum(1 for r in valid if r["status"] == "SAFE")
    unmasked= len(valid) - masked
    errors  = len(results) - len(valid)

    print("\n" + "─" * 60)
    print(f"  SUMMARY")
    print("─" * 60)
    print(f"  Total images    : {len(results)}")
    print(f"  ✅ With mask    : {masked}")
    print(f"  ❌ Without mask : {unmasked}")
    if errors:
        print(f"  ⚠️  Errors       : {errors}")
    print("─" * 60)

def save_results(results: list, output_file: str = "results.txt"):
    """Write prediction results to a text file."""
    with open(output_file, "w") as f:
        f.write("Face Mask Detection Results\n")
        f.write("=" * 60 + "\n\n")
        for r in results:
            if r["error"]:
                f.write(f"ERROR   | {r['file']} | {r['error']}\n")
            else:
                f.write(
                    f"{r['status']:<7} | {r['file']:<40} | "
                    f"{r['label']:<15} | Confidence: {r['confidence']*100:.1f}%\n"
                )
    print(f"\n[INFO] Results saved to: {output_file}")

# ── Main ────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()

    # Load model
    if not os.path.isfile(args.model):
        print(f"[ERROR] Model file not found: {args.model}")
        print("  Run train.py first to generate the model.")
        sys.exit(1)

    print(f"[INFO] Loading model: {args.model}")
    model = load_model(args.model)
    print(f"[INFO] Model loaded successfully\n")
    print("─" * 60)

    # Single image mode
    if args.image:
        if not os.path.isfile(args.image):
            print(f"[ERROR] Image not found: {args.image}")
            sys.exit(1)

        result = predict_single(model, args.image, args.threshold)
        print_result(result)

        if args.save:
            save_results([result])

    # Directory mode
    elif args.dir:
        if not os.path.isdir(args.dir):
            print(f"[ERROR] Directory not found: {args.dir}")
            sys.exit(1)

        print(f"[INFO] Scanning directory: {args.dir}\n")
        results = predict_directory(model, args.dir, args.threshold)
        print_summary(results)

        if args.save:
            save_results(results)


if __name__ == "__main__":
    main()
