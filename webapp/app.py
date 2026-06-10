import sys
import os
import tempfile
import base64

# -------------------------------------------------
# Add project root to Python path
# -------------------------------------------------
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import streamlit as st
import cv2
import tensorflow as tf

from src.gradcam_visualization import (
    preprocess_image,
    make_gradcam_heatmap,
    overlay_gradcam,
    load_trained_model
)

# -------------------------------------------------
# Page configuration
# -------------------------------------------------
st.set_page_config(
    page_title="GlucoScan",
    layout="wide"
)

# -------------------------------------------------
# Background Image with Brightness Overlay
# -------------------------------------------------
def set_background(image_path):
    with open(image_path, "rb") as img:
        encoded = base64.b64encode(img.read()).decode()

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-image: 
                linear-gradient(rgba(0,0,0,0.55), rgba(0,0,0,0.55)),
                url("data:image/png;base64,{encoded}");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }}

        h1, h2, h3, h4, h5, h6, p, span, label {{
            color: #ffffff !important;
        }}

        .block-container {{
            padding-top: 2rem;
        }}
        </style>
        """,
        unsafe_allow_html=True
    )

# 🔥 Set your dashboard background here
set_background(
    r"C:\Users\adith\GlaucoScan\Wallpaper\Gemini_Generated_Image_toenditoenditoen.png"
)

# -------------------------------------------------
# Header Section
# -------------------------------------------------
st.markdown("<h1 style='text-align:center;'>🩺 GlucoScan</h1>", unsafe_allow_html=True)
st.markdown(
    "<h4 style='text-align:center;'>AI-Based Glaucoma Detection with Explainable AI</h4>",
    unsafe_allow_html=True
)

st.markdown(
    "<p style='text-align:center; font-size:14px;'>"
    "⚠️ Clinical decision support only. Not a replacement for medical diagnosis."
    "</p>",
    unsafe_allow_html=True
)

st.markdown("---")

# -------------------------------------------------
# Load model (cached)
# -------------------------------------------------
@st.cache_resource
def load_model():
    return load_trained_model("models/glaucoma_model.h5")

model = load_model()

# -------------------------------------------------
# Detect last convolution layer
# -------------------------------------------------
last_conv_layer_name = None
for layer in reversed(model.layers):
    if len(layer.output.shape) == 4:
        last_conv_layer_name = layer.name
        break

# -------------------------------------------------
# Image uploader (centered)
# -------------------------------------------------
st.markdown("### 📤 Upload Retinal Fundus Image")
uploaded_file = st.file_uploader(
    "",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:

    with tempfile.NamedTemporaryFile(delete=False, suffix=".jpg") as tmp:
        tmp.write(uploaded_file.read())
        image_path = tmp.name

    try:
        with st.spinner("🔍 Analyzing retinal image..."):

            img_array = preprocess_image(image_path)

            # IMPORTANT: model predicts P(NORMAL)
            p_normal = float(model.predict(img_array)[0][0])
            p_glaucoma = 1.0 - p_normal

            THRESHOLD = 0.53

            if p_glaucoma >= THRESHOLD:
                label = "Glaucoma Detected"
                confidence = p_glaucoma * 100
                box = st.error
            else:
                label = "Normal Eye"
                confidence = p_normal * 100
                box = st.success

            heatmap = make_gradcam_heatmap(
                img_array,
                model,
                last_conv_layer_name
            )

            gradcam_img = overlay_gradcam(image_path, heatmap)

        # -------------------------------------------------
        # Results Section (SIDE BY SIDE)
        # -------------------------------------------------
        st.markdown("## 🧠 Analysis Result")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### 🖼 Original Image")
            st.image(
                image_path,
                width=350
            )

        with col2:
            st.markdown("#### 🔍 Grad-CAM Explanation")
            st.image(
                cv2.cvtColor(gradcam_img, cv2.COLOR_BGR2RGB),
                width=350
            )

        st.markdown("---")

        # -------------------------------------------------
        # Prediction Summary (CENTERED)
        # -------------------------------------------------
        box(f"**{label}**")
        st.markdown(
            f"<h4 style='text-align:center;'>Confidence: {confidence:.2f}%</h4>",
            unsafe_allow_html=True
        )

        st.markdown(
            f"<p style='text-align:center;'>"
            f"P(Glaucoma): {p_glaucoma:.3f} | P(Normal): {p_normal:.3f}"
            f"</p>",
            unsafe_allow_html=True
        )

    except Exception as e:
        st.error("❌ Error processing the image.")
        st.exception(e)

    finally:
        os.remove(image_path)
