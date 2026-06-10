import os
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.resnet50 import preprocess_input
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve
)

# -------------------- CONFIG --------------------
MODEL_PATH = os.path.join("models", "glaucoma_model.h5")
TEST_DIR = os.path.join("data", "raw", "rimone_dl", "test")

IMG_SIZE = (224, 224)
BATCH_SIZE = 16

# Default threshold (can be tuned)
THRESHOLD = 0.5

# -------------------- LOAD MODEL --------------------
print("📦 Loading model...")
model = load_model(MODEL_PATH)

# -------------------- DATA GENERATOR --------------------
test_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

test_generator = test_datagen.flow_from_directory(
    TEST_DIR,
    target_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    class_mode="binary",
    shuffle=False
)

# -------------------- PREDICTIONS --------------------
print("🔍 Running predictions...")
y_prob = model.predict(test_generator, verbose=1).ravel()
y_true = test_generator.classes

# Apply decision threshold
y_pred = (y_prob >= THRESHOLD).astype(int)

# -------------------- METRICS --------------------
print(f"\n📊 Evaluation using threshold = {THRESHOLD}\n")

print("Class indices:", test_generator.class_indices)

print("\nClassification Report:")
print(
    classification_report(
        y_true,
        y_pred,
        target_names=list(test_generator.class_indices.keys())
    )
)

cm = confusion_matrix(y_true, y_pred)
print("Confusion Matrix:\n", cm)

# -------------------- ROC AUC --------------------
auc = roc_auc_score(y_true, y_prob)
print(f"\nROC AUC: {auc:.4f}")

# -------------------- ROC CURVE --------------------
fpr, tpr, thresholds = roc_curve(y_true, y_prob)

plt.figure(figsize=(6, 6))
plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
plt.plot([0, 1], [0, 1], "k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()
plt.grid(True)
plt.show()

# -------------------- OPTIONAL: BEST THRESHOLD INFO --------------------
youden_index = tpr - fpr
best_idx = np.argmax(youden_index)
best_threshold = thresholds[best_idx]

print(f"✅ Suggested optimal threshold (Youden’s J): {best_threshold:.3f}")
