# GlaucoScan — AI-Based Glaucoma Detection from Retinal Images

An AI-powered glaucoma screening system that analyzes **retinal fundus images** using **deep learning** to automatically detect glaucoma and provide interpretable visual explanations using **Grad-CAM**.

The system is designed to assist in **early glaucoma detection**, improving accessibility to screening and supporting clinical decision-making.

---

## What It Does

1. User uploads a retinal fundus image
2. Image undergoes preprocessing (resizing, normalization, augmentation)
3. CNN model analyzes retinal features
4. AI predicts **Glaucoma / Normal** classification
5. Grad-CAM heatmap highlights important retinal regions
6. Results are displayed through a web-based interface

---

## Features

* Automated glaucoma detection from retinal images
* CNN-based deep learning classification
* Grad-CAM visual explainability
* Real-time prediction interface
* Fundus image preprocessing pipeline
* Binary classification (Glaucoma / Normal)
* User-friendly web application

---

## Tech Stack

| Layer            | Technology             |
| ---------------- | ---------------------- |
| Frontend         | HTML, CSS, JavaScript  |
| Backend          | Python + Flask/FastAPI |
| Deep Learning    | TensorFlow / Keras     |
| Image Processing | OpenCV, NumPy          |
| Visualization    | Grad-CAM               |
| Model Training   | CNN                    |

---

## Project Structure

```text
GlaucoScan/
│
├── data/
│   ├── raw/                     # Original retinal fundus images
│   └── processed/               # Preprocessed images
│
├── src/
│   ├── preprocessing.py         # Image preprocessing pipeline
│   ├── train_model.py           # CNN model training
│   ├── evaluate_model.py        # Model evaluation
│   ├── gradcam_visualization.py # Grad-CAM heatmap generation
│
├── models/
│   └── glaucoma_model.h5        # Trained model
│
├── notebooks/
│   └── exploratory_data_analysis.ipynb
│
├── webapp/
│   ├── app.py                   # Web application backend
│   ├── templates/               # HTML templates
│   └── static/                  # CSS, JS, images
│
├── requirements.txt
├── README.md
└── LICENSE
```

---

## Setup Instructions

### 1. Clone the Repository

```bash
git clone <repo-url>
cd GlaucoScan
```

---

### 2. Create Virtual Environment

```bash
python -m venv venv
```

#### Windows

```bash
venv\Scripts\activate
```

#### Mac/Linux

```bash
source venv/bin/activate
```

---

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

### 4. Train the Model

```bash
python src/train_model.py
```

This trains the CNN model and saves:

```text
models/glaucoma_model.h5
```

---

### 5. Run Evaluation

```bash
python src/evaluate_model.py
```

Evaluation includes:

* Accuracy
* Precision
* Recall
* F1-Score
* Confusion Matrix

---

### 6. Generate Grad-CAM Visualization

```bash
python src/gradcam_visualization.py
```

This generates heatmaps highlighting retinal regions influencing prediction.

---

### 7. Run Web Application

```bash
cd webapp
python app.py
```

Open browser:

```text
http://localhost:5000
```

---

## Workflow

```text
Retinal Fundus Image
          ↓
Image Preprocessing
(Resize + Normalize)
          ↓
CNN Feature Extraction
          ↓
Classification Layer
(Glaucoma / Normal)
          ↓
Grad-CAM Heatmap
          ↓
Web Application Result
```

---

## Model Performance Metrics

The proposed model is evaluated using:

* Accuracy
* Precision
* Recall
* F1-score
* ROC-AUC
* Confusion Matrix

---

## Input

* Retinal Fundus Image
* Supported Formats: JPG, JPEG, PNG

---

## Output

The system generates:

* Glaucoma Prediction
* Confidence Score
* Grad-CAM Heatmap
* Clinical Visual Interpretation

---

## Future Improvements

* Multi-class glaucoma severity detection
* Mobile application deployment
* Cloud-based screening system
* Larger retinal image datasets
* Transfer learning using ResNet/EfficientNet

---

## Research Domain

* Artificial Intelligence
* Medical Image Analysis
* Deep Learning
* Ophthalmology
* Computer Vision
* Healthcare AI

---

## License

This project is developed for academic and research purposes.
