# Face Mask Detection

A deep learning project that detects whether a person is wearing a face mask in an image. Built using **MobileNetV2 transfer learning** with TensorFlow/Keras, trained on ~7,500 real-world face images.

This project was developed as part of a Computer Vision course and demonstrates image classification, transfer learning, and fine-tuning on a binary classification problem.

---

## Demo

```
python predict.py --image test.jpg

  ✅  test.jpg                                  With Mask        Confidence: 97.3%
```

---

## Project Structure

```
face-mask-detection/
├── train.py            # Model training script (MobileNetV2 + fine-tuning)
├── predict.py          # CLI inference on single image or directory
├── requirements.txt    # Python dependencies
├── data/               # Dataset directory (created after download)
│   ├── with_mask/      # Images of people wearing masks
│   └── without_mask/   # Images of people without masks
├── mask_detector.h5    # Saved model (generated after training)
└── training_results.png# Accuracy/loss curves (generated after training)
```

---

## Setup

### 1. Clone the Repository

```bash
git clone https://github.com/<your-username>/face-mask-detection.git
cd face-mask-detection
```

### 2. Create a Virtual Environment (Recommended)

```bash
python -m venv venv

# On Windows
venv\Scripts\activate

# On macOS/Linux
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Download the Dataset

This project uses the [Face Mask Dataset by Omkar Gurav](https://www.kaggle.com/datasets/omkargurav/face-mask-dataset) from Kaggle (~7,500 images, two balanced classes).

**Option A — Kaggle CLI (recommended):**

```bash
# Set up Kaggle API credentials first:
# 1. Go to https://www.kaggle.com/settings → API → Create New Token
# 2. Place the downloaded kaggle.json in ~/.kaggle/ (Linux/macOS)
#    or C:\Users\<username>\.kaggle\ (Windows)

kaggle datasets download -d omkargurav/face-mask-dataset
unzip face-mask-dataset.zip -d data
```

**Option B — Manual download:**

1. Visit: https://www.kaggle.com/datasets/omkargurav/face-mask-dataset
2. Click **Download**
3. Unzip to the `data/` folder inside the project

After either option, verify the structure:
```
data/
├── with_mask/       # ~3,725 images
└── without_mask/    # ~3,828 images
```

---

## Training

```bash
python train.py
```

**Optional arguments:**

| Argument   | Default              | Description                     |
|------------|----------------------|---------------------------------|
| `--data`   | `data/`              | Path to dataset directory       |
| `--epochs` | `20`                 | Number of training epochs       |
| `--batch`  | `32`                 | Batch size                      |
| `--output` | `mask_detector.h5`   | Output model filename           |

**Example with custom arguments:**

```bash
python train.py --epochs 30 --batch 64 --output my_model.h5
```

Training runs in two phases:
1. **Phase 1** — Only the classification head is trained (base model frozen)
2. **Phase 2** — Top 30 layers of MobileNetV2 are unfrozen for fine-tuning

Expected training time: ~10–20 minutes on CPU, ~3–5 minutes on GPU.

After training, `training_results.png` is saved with accuracy and loss curves.

---

## Prediction

### Single Image

```bash
python predict.py --image path/to/photo.jpg
```

### Entire Directory

```bash
python predict.py --dir path/to/folder/
```

### Save Results to File

```bash
python predict.py --dir test_images/ --save
# Output saved to results.txt
```

### Use a Custom Model

```bash
python predict.py --image photo.jpg --model my_model.h5
```

**Supported image formats:** `.jpg`, `.jpeg`, `.png`, `.bmp`, `.webp`

---

## How It Works

### Model Architecture

| Layer                     | Description                              |
|---------------------------|------------------------------------------|
| MobileNetV2 (pretrained)  | Feature extractor, ImageNet weights      |
| GlobalAveragePooling2D    | Reduces spatial dimensions               |
| Dense(128, relu)          | Fully connected layer                    |
| Dropout(0.3)              | Regularization                           |
| Dense(1, sigmoid)         | Binary output (mask / no mask)           |

### Training Strategy

- **Transfer learning:** MobileNetV2 pretrained on ImageNet provides strong visual features out of the box
- **Two-phase training:** Head-only training first, then fine-tuning top layers prevents catastrophic forgetting
- **Data augmentation:** Random rotations, flips, zoom, and shifts to improve generalization
- **Callbacks:** Early stopping, model checkpointing, and learning rate reduction on plateau

### Dataset

- ~7,553 images total
- Two balanced classes: `with_mask` (3,725) and `without_mask` (3,828)
- 80/20 train/validation split

---

## Results

| Metric              | Value     |
|---------------------|-----------|
| Validation Accuracy | ~97–99%   |
| Validation Loss     | ~0.05     |
| Model Size          | ~14 MB    |

---

## Requirements

- Python 3.8+
- TensorFlow 2.10+
- 4 GB RAM minimum
- GPU optional (speeds up training significantly)

---

## License

MIT License. Dataset credit: Omkar Gurav (Kaggle).
