# 🫁 Pneumonia Detection using Transfer Learning


## 🎯 Overview

This project implements a **binary classification system** to detect pneumonia in chest X-ray images using deep learning with **transfer learning**. The model leverages pre-trained ImageNet weights to achieve high accuracy while maintaining computational efficiency.

### Key Highlights
- ✅ **90.22% Overall Test Accuracy**
- ✅ **98.46% Pneumonia Detection Recall** (crucial for medical diagnosis)
- ✅ **Multi-model Support** (VGG16, ResNet50, EfficientNetB0)
- ✅ **Grad-CAM Visualization** for explainability
- ✅ **Class Balancing** using weighted loss
- ✅ **Production-ready** model export formats

---

## 📊 Dataset

### Source
- **Dataset**: [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
- **Total Images**: 5,856 X-ray images
- **Classes**: 2 (NORMAL, PNEUMONIA)
- **Format**: JPEG images, 224×224 pixels

### Data Distribution

```
Dataset Split          NORMAL    PNEUMONIA    Total
─────────────────────────────────────────────────
Training              1,341       3,875      5,216
Validation               8           8         16
Testing                234         390        624
```

---

## ✨ Features

### 🤖 Deep Learning
- **Transfer Learning**: Pre-trained ImageNet weights
- **Two-Phase Training**:
  - Phase 1: Feature extraction (frozen base layers)
  - Phase 2: Fine-tuning (selective layer unfreezing)
- **Regularization**: Dropout, L2 regularization, batch normalization

### 📈 Data Processing
- Automated dataset preprocessing
- Image augmentation (rotation, zoom, flip, brightness)
- Normalization and resizing
- Train-validation-test split management

### 📊 Evaluation & Metrics
- Multi-class metrics: Precision, Recall, F1-Score
- ROC-AUC curves
- Confusion matrices
- Detailed classification reports

### 🔍 Explainability
- **Grad-CAM Heatmaps**: Visualize model focus regions
- Saliency maps for interpretability
- Attention visualization

---

## 📁 Project Structure

```
pneumonia-detection/
├── README.md                    # Project documentation
├── requirements.txt             # Python dependencies
├── LICENSE                      # MIT License
├── .gitignore                   # Git ignore rules
│
├── src/                         # Source code
│   ├── __init__.py
│   ├── data_loader.py          # Dataset management
│   ├── model.py                # Model architecture
│   ├── train.py                # Training pipeline
│   ├── evaluate.py             # Evaluation metrics
│   ├── inference.py            # Prediction pipeline
│   └── utils.py                # Helper functions
│
├── notebooks/                   # Jupyter notebooks
│   ├── 01_EDA.ipynb            # Exploratory Data Analysis
│   ├── 02_Preprocessing.ipynb  # Data preprocessing
│   ├── 03_Training.ipynb       # Model training
│   └── 04_Evaluation.ipynb     # Testing & inference
│
├── data/                        # Dataset folder
│   ├── raw/                    # Original dataset
│   ├── processed/              # Preprocessed data
│   └── splits/                 # Train-val-test splits
│
├── models/                      # Trained models
│   ├── vgg16_pneumonia.keras
│   ├── resnet50_pneumonia.keras
│   └── efficientnet_pneumonia.keras
│
├── results/                     # Results & visualizations
│   ├── training_history.json
│   ├── evaluation_metrics.json
│   ├── confusion_matrix.png
│   └── class_distribution.png
│
├── configs/                     # Configuration files
│   ├── config.yaml
│   └── hyperparameters.json
│
├── scripts/                     # Utility scripts
│   ├── download_dataset.py
│   └── preprocess.py
│
└── tests/                       # Unit tests
```

---

## 🚀 Installation

### Prerequisites
- Python 3.8+
- pip or conda
- 4GB+ RAM
- GPU (optional, CUDA 11+)

### Setup Steps

```bash
# Clone repository
git clone <repository-url>
cd pneumonia-detection

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

---

## 🔧 Usage

### 1. Data Preparation

```python
from src.data_loader import DataLoader

data_loader = DataLoader(data_dir='data/raw/')
train_ds, val_ds, test_ds = data_loader.prepare_datasets(
    image_size=(224, 224),
    batch_size=32,
    augmentation=True
)
```

### 2. Model Training

```python
from src.model import PneumoniaDetectionModel
from src.train import Trainer

model = PneumoniaDetectionModel(base_model='efficientnet')
trainer = Trainer(model=model)
history = trainer.train(train_ds, val_ds, epochs=50)
```

### 3. Evaluation

```python
from src.evaluate import Evaluator

evaluator = Evaluator(model=model)
metrics = evaluator.evaluate(test_ds)
print(f"Accuracy: {metrics['accuracy']:.4f}")
print(f"Recall: {metrics['recall']:.4f}")
```

### 4. Inference

```python
from src.inference import PneumoniaDetector

detector = PneumoniaDetector(model_path='models/efficientnet_pneumonia.keras')
prediction, confidence = detector.predict('path/to/xray.jpeg')
print(f"Prediction: {prediction}, Confidence: {confidence:.2%}")
```

---

## 🧠 Model Architecture

### Transfer Learning Strategy

```
ImageNet Pre-trained Base
        ↓
[Frozen Layers] ← Phase 1
        ↓
Global Average Pooling
        ↓
Dense(256) + ReLU + Dropout
        ↓
Dense(128) + ReLU + Dropout
        ↓
Dense(2) + Softmax [NORMAL/PNEUMONIA]
        ↓
[Partially Unfrozen] ← Phase 2
```

### Model Comparison

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| VGG16 | 89.58% | 0.95 | 0.92 | 0.93 |
| ResNet50 | 91.35% | 0.93 | 0.97 | 0.95 |
| **EfficientNetB0** | **90.22%** | **0.87** | **0.98** | **0.93** |

---

## 📊 Results & Performance

### Test Set Results

```
Overall Accuracy: 90.22%

Class-wise Metrics:
┌─────────────┬──────────┬────────┬──────────┬─────────┐
│ Class       │ Precision│ Recall │ F1-Score │ Support │
├─────────────┼──────────┼────────┼──────────┼─────────┤
│ NORMAL      │   0.97   │ 0.76   │   0.85   │   234   │
│ PNEUMONIA   │   0.87   │ 0.98   │   0.93   │   390   │
├─────────────┼──────────┼────────┼──────────┼─────────┤
│ Avg/Total   │   0.91   │ 0.90   │   0.90   │   624   │
└─────────────┴──────────┴────────┴──────────┴─────────┘
```

### Key Metrics

- **High Recall (98.46%)** for Pneumonia: Minimizes false negatives - critical for medical screening
- **Balanced Precision (86.67%)**: Acceptable false positive rate
- **Sensitivity (98.5%)**: Excellent for clinical screening
- **Specificity (76.5%)**: Good, clinicians can review borderline cases

### Sample Predictions

```
Image                              True Label    Predicted    Confidence
NORMAL2-IM-0336-0001.jpeg         NORMAL        NORMAL       94.6% ✅
IM-0101-0001.jpeg                 NORMAL        NORMAL       50.9% ✅
person1676_virus_2892.jpeg        PNEUMONIA     PNEUMONIA    100.0% ✅
person1650_virus_2852.jpeg        PNEUMONIA     PNEUMONIA    99.9% ✅
```

---

## 🔬 Medical Considerations

### Clinical Usage
✅ **Do Use For**:
- Automated preliminary screening
- Prioritizing cases for specialist review
- Supporting radiologist decision-making

❌ **Don't Use For**:
- Standalone diagnostic decisions
- Without expert validation

---

## 📦 Model Export

### Save Models

```python
# TensorFlow Keras
model.save('models/pneumonia_model.keras')

# TensorFlow Lite (Mobile)
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()
with open('models/pneumonia_model.tflite', 'wb') as f:
    f.write(tflite_model)
```

---

## 📚 References

- [ImageNet Transfer Learning](https://www.tensorflow.org/tutorials/images/transfer_learning)
- [Grad-CAM Visualization](https://arxiv.org/abs/1610.02055)
- [Chest X-Ray Dataset](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

---

## 📜 License

MIT License - See [LICENSE](LICENSE) file for details

---

## 👨‍🎓 About

**Final Year Engineering Experiment** - Pneumonia Detection using Deep Learning

---

<div align="center">

Made with ❤️ for Medical AI Research

⭐ **Star this repository if you find it helpful!**

</div>
