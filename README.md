# Deepfake Detection Using ResNeXt50, BiLSTM and Attention Mechanism

## Overview

Deepfake videos generated using modern AI techniques such as GANs and neural rendering pose significant challenges to digital media authenticity. This project presents a hybrid deep learning framework that detects manipulated videos by analyzing both spatial and temporal inconsistencies.

The proposed system combines:

* MTCNN for face detection
* ResNeXt50 for spatial feature extraction
* Bidirectional LSTM (BiLSTM) for temporal modeling
* Attention Mechanism for frame importance weighting

The model classifies videos as **REAL** or **FAKE** by analyzing facial regions extracted from video sequences.

---

## Features

* Automated face extraction from videos
* Temporal frame sampling
* Deep learning-based spatial feature extraction
* BiLSTM sequence modeling
* Attention-based frame selection
* Real/Fake video classification
* GPU accelerated training using PyTorch

---

## System Architecture

```text
Input Video
      │
      ▼
Frame Extraction
      │
      ▼
MTCNN Face Detection
      │
      ▼
Face Cropping & Preprocessing
      │
      ▼
ResNeXt50 Feature Extraction
      │
      ▼
BiLSTM Temporal Modeling
      │
      ▼
Attention Mechanism
      │
      ▼
Fully Connected Layer
      │
      ▼
Real / Fake Prediction
```

---

## Dataset

The model was trained on a balanced dataset constructed from publicly available deepfake datasets:

* DeepFake Detection Challenge (DFDC)
* FaceForensics++
* Celeb-DF

### Training Dataset

| Class | Samples |
| ----- | ------- |
| Real  | 250     |
| Fake  | 250     |

### Testing Dataset

| Class | Samples |
| ----- | ------- |
| Real  | 100     |
| Fake  | 100     |

---

## Model Configuration

### ResNeXt50

* Pretrained on ImageNet
* Used as feature extractor
* Output Feature Dimension: 2048

### BiLSTM

| Parameter     | Value |
| ------------- | ----- |
| Input Size    | 2048  |
| Hidden Size   | 512   |
| Layers        | 1     |
| Bidirectional | True  |

### Training Configuration

| Parameter       | Value         |
| --------------- | ------------- |
| Optimizer       | Adam          |
| Batch Size      | 8             |
| Epochs          | 15            |
| Sequence Length | 16            |
| Loss Function   | Cross Entropy |

---

## Training Strategy

### Stage 1: Warmup Training

* ResNeXt50 backbone frozen
* Only BiLSTM, Attention and Classifier trained

### Stage 2: Fine-Tuning

* Entire network unfrozen
* End-to-end training performed

Additional optimizations:

* Transfer Learning
* Mixed Precision Training (AMP)
* Dataset Balancing
* Temporal Attention

---

## Results

### Validation Performance

| Metric              | Score |
| ------------------- | ----- |
| Validation Accuracy | 87%   |

### Test Performance

| Metric    | Score  |
| --------- | ------ |
| Accuracy  | 74.00% |
| Precision | 68.46% |
| Recall    | 89.00% |
| F1 Score  | 77.39% |
| ROC-AUC   | 84.12% |

---

## Technologies Used

* Python
* PyTorch
* OpenCV
* MTCNN
* ResNeXt50
* BiLSTM
* Attention Mechanism
* NumPy
* Scikit-Learn
* Matplotlib
* Google Colab

---

## Future Improvements

* Vision Transformers (ViT)
* Video Transformers
* Audio-Visual Deepfake Detection
* Real-Time Deepfake Detection
* Larger DFDC Dataset Training
* Mobile and Web Deployment

---

## Authors

* Azfaar Khan
* Zahid Zubair
* Md Anas

Department of Computer Science & Engineering

Sant Longowal Institute of Engineering and Technology (SLIET), Punjab

---

## License

This project is intended for academic and research purposes.
