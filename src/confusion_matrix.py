import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import confusion_matrix, classification_report

# -------------------------------------------------
# CONFIGURATION
# -------------------------------------------------
MODEL_PATH = "models/glaucoma_model.h5"
TEST_DIR = "data/raw/rimone_dl/test"
IMG_SIZE = (224, 224)
BATCH_SIZE = 16

# ROC-optimized threshold (same as Streamlit)
THRESHOLD = 0.53

# -------------------------------------------------
# LOAD MODEL
# -------------------------------------------------
print("🔄 Loading model...")
model = load_model(MODEL_PATH)

# -------------------------------------------------
# DATA GENERATOR (NO SHUFFLING!)
# -------------------------------------------------
test_datagen = ImageDataGenerator(
    preprocessing_function=None  # preprocessing handled manually
)

test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False
)

print("\nClass indices:", test_generator.class_indices)
# Expected: {'glaucoma': 0, 'normal': 1}

# -------------------------------------------------
# PREDICTION
# -------------------------------------------------
print("\n🔍 Running predictions on test set...")

# Model outputs P(NORMAL)
p_normal = model.predict(test_generator, verbose=1).ravel()
p_glaucoma = 1.0 - p_normal

# Ground truth labels
y_true = test_generator.classes  # 0 = glaucoma, 1 = normal

# Apply threshold on P(glaucoma)
y_pred = (p_glaucoma >= THRESHOLD).astype(int)

# -------------------------------------------------
# CLASSIFICATION REPORT
# -------------------------------------------------
print("\n📊 Classification Report:\n")
print(
    classification_report(
        y_true,
        y_pred,
        target_names=["Glaucoma", "Normal"]
    )
)

# -------------------------------------------------
# CONFUSION MATRIX
# -------------------------------------------------
cm = confusion_matrix(y_true, y_pred)

print("\nConfusion Matrix:\n")
print(cm)

# -------------------------------------------------
# PLOT CONFUSION MATRIX
# -------------------------------------------------
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Glaucoma", "Normal"],
    yticklabels=["Glaucoma", "Normal"]
)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix – GlaucoScan")
plt.tight_layout()
plt.show()
