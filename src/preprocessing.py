import cv2
import numpy as np
from tensorflow.keras.applications.resnet50 import preprocess_input

# -------------------------------------------------
# Global configuration
# -------------------------------------------------
IMG_SIZE = (224, 224)

# -------------------------------------------------
# Unified preprocessing function
# -------------------------------------------------
def preprocess_image(image_path):
    """
    Unified preprocessing for GlaucoScan (ResNet50).

    This function MUST be used consistently for:
    - Training
    - Evaluation
    - Streamlit inference
    - Grad-CAM visualization

    Steps:
    1. Read image from disk
    2. Convert BGR → RGB
    3. Resize to 224×224
    4. Convert to float32
    5. Expand batch dimension
    6. Apply ImageNet preprocessing
    """

    # Read image
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"❌ Cannot read image: {image_path}")

    # BGR → RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Resize
    image = cv2.resize(image, IMG_SIZE)

    # Convert to float32
    image = image.astype(np.float32)

    # Add batch dimension
    image = np.expand_dims(image, axis=0)

    # 🔥 CRITICAL: ResNet50 ImageNet preprocessing
    image = preprocess_input(image)

    return image


# -------------------------------------------------
# Test block (RUN ONCE, THEN REMOVE OR COMMENT)
# -------------------------------------------------
if __name__ == "__main__":
    test_image_path = "data/raw/rimone_dl/train/glaucoma/r1_Im069.png"

    print("🔍 Testing preprocessing pipeline...")
    img = preprocess_image(test_image_path)

    print("✅ Preprocessing successful")
    print("Shape:", img.shape)       # Expected: (1, 224, 224, 3)
    print("Dtype:", img.dtype)       # Expected: float32
    print("Min value:", img.min())   # Expected: negative values
    print("Max value:", img.max())   # Expected: positive values
