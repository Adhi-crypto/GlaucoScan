import tensorflow as tf
import numpy as np
import cv2
import matplotlib.pyplot as plt
import os
from tensorflow.keras.applications.resnet50 import preprocess_input

# -------------------------------
# Load trained model
# -------------------------------
def load_trained_model(model_path):
    return tf.keras.models.load_model(model_path)

# -------------------------------
# Preprocess image (ResNet50 compatible)
# -------------------------------
def preprocess_image(image_path, img_size=(224, 224)):
    img = cv2.imread(image_path)

    if img is None:
        raise FileNotFoundError(f"Image not found at path: {image_path}")

    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, img_size)
    img = np.expand_dims(img, axis=0)

    # 🔥 CRITICAL FIX
    img = preprocess_input(img)

    return img

# -------------------------------
# Grad-CAM heatmap generator
# -------------------------------
def make_gradcam_heatmap(img_array, model, last_conv_layer_name):

    grad_model = tf.keras.models.Model(
        inputs=model.inputs,
        outputs=[model.get_layer(last_conv_layer_name).output, model.output]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(img_array)
        loss = predictions[:, 0]   # Binary classification

    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))

    conv_outputs = conv_outputs[0]
    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)

    heatmap = tf.maximum(heatmap, 0)
    heatmap /= tf.reduce_max(heatmap) + tf.keras.backend.epsilon()

    return heatmap.numpy()

# -------------------------------
# Overlay heatmap on image
# -------------------------------
def overlay_gradcam(image_path, heatmap, alpha=0.4):

    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (224, 224))

    heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))
    heatmap = np.uint8(255 * heatmap)
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

    # ✅ Correct overlay
    overlay = cv2.addWeighted(image, 1 - alpha, heatmap, alpha, 0)
    return overlay

# -------------------------------
# MAIN (Standalone Test)
# -------------------------------
if __name__ == "__main__":

    model_path = "models/glaucoma_model.h5"

    # ✅ Use RAW RIM-ONE DL image
    
    image_path = "data/raw/rimone_dl/train/normal/r1_Im001.png"


    model = load_trained_model(model_path)

    # Automatically pick last convolution layer
    last_conv_layer_name = None
    for layer in reversed(model.layers):
        if len(layer.output.shape) == 4:
            last_conv_layer_name = layer.name
            break

    print(f"Using last conv layer: {last_conv_layer_name}")

    img_array = preprocess_image(image_path)
    heatmap = make_gradcam_heatmap(img_array, model, last_conv_layer_name)
    output = overlay_gradcam(image_path, heatmap)

    plt.figure(figsize=(6, 6))
    plt.imshow(output)
    plt.axis("off")
    plt.title("Grad-CAM Visualization (Corrected)")
    plt.show()
