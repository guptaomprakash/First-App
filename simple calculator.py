from io import BytesIO

import numpy as np
from PIL import Image
import streamlit as st

st.set_page_config(
    page_title="Intelligent Color-Blind Assistance",
    page_icon="🎨",
    layout="wide",
)

st.title("🎨 Intelligent System for Color-Blind Assistance")
st.write(
    "Upload an image or capture one with your camera. "
    "The app applies color-blind assistance and a deep-learning-ready analysis pipeline."
)


# ---------- Image processing helpers ----------
def to_array(image: Image.Image) -> np.ndarray:
    rgb_image = image.convert("RGB")
    return np.asarray(rgb_image, dtype=np.float32) / 255.0


def to_image(image_array: np.ndarray) -> Image.Image:
    clipped = np.clip(image_array * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(clipped)


def apply_daltonization(rgb: np.ndarray, mode: str = "Deuteranopia") -> np.ndarray:
    """
    Simple daltonization-style correction matrix.
    This is not a replacement for a fully trained deep model,
    but gives practical enhancement for common color-vision deficiencies.
    """
    matrices = {
        "Protanopia": np.array(
            [
                [0.0, 1.05118294, -0.05116099],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
        ),
        "Deuteranopia": np.array(
            [
                [1.0, 0.0, 0.0],
                [0.9513092, 0.0, 0.04866992],
                [0.0, 0.0, 1.0],
            ]
        ),
        "Tritanopia": np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [-0.86744736, 1.86727089, 0.0],
            ]
        ),
    }
    matrix = matrices[mode]

    flat = rgb.reshape(-1, 3)
    corrected = flat @ matrix.T

    # Error-based enhancement to improve edge/color separability
    error = flat - corrected
    boost = np.array(
        [
            [0.0, 0.7, 0.7],
            [0.7, 0.0, 0.7],
            [0.7, 0.7, 0.0],
        ]
    )
    enhanced = corrected + error @ boost.T
    return np.clip(enhanced.reshape(rgb.shape), 0.0, 1.0)


def contrast_assist(rgb: np.ndarray, strength: float) -> np.ndarray:
    luminance = 0.2126 * rgb[:, :, 0] + 0.7152 * rgb[:, :, 1] + 0.0722 * rgb[:, :, 2]
    luminance = np.expand_dims(luminance, axis=2)
    high_contrast = np.where(luminance > 0.5, 1.0, 0.0)
    return np.clip((1 - strength) * rgb + strength * high_contrast, 0.0, 1.0)


def run_deep_learning_inference_stub(rgb: np.ndarray) -> dict:
    """
    Deep-learning-ready placeholder.
    Replace this with a trained model inference block (e.g., TensorFlow/PyTorch).
    """
    red = float(np.mean(rgb[:, :, 0]))
    green = float(np.mean(rgb[:, :, 1]))
    blue = float(np.mean(rgb[:, :, 2]))

    if red > green and red > blue:
        dominant = "Red-dominant"
    elif green > red and green > blue:
        dominant = "Green-dominant"
    else:
        dominant = "Blue-dominant"

    confidence = round(max(red, green, blue), 3)
    return {
        "dominant_color_pattern": dominant,
        "confidence": confidence,
        "note": "Replace stub with your CNN/ViT model for true deep-learning predictions.",
    }


# ---------- Input section ----------
st.subheader("1) Select input source")
input_mode = st.radio("Image source", ["Upload image", "Open camera"])

uploaded_file = None
camera_file = None

if input_mode == "Upload image":
    uploaded_file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png"])
else:
    camera_file = st.camera_input("Open camera and capture image")

image_source = uploaded_file if uploaded_file is not None else camera_file

if image_source is not None:
    original_image = Image.open(image_source)
    original_array = to_array(original_image)

    st.subheader("2) Assistance settings")
    col_a, col_b = st.columns(2)

    with col_a:
        deficiency = st.selectbox(
            "Color-vision deficiency profile",
            ["Deuteranopia", "Protanopia", "Tritanopia"],
        )
    with col_b:
        contrast_strength = st.slider("Contrast assist strength", 0.0, 1.0, 0.25, 0.05)

    corrected_array = apply_daltonization(original_array, deficiency)
    assisted_array = contrast_assist(corrected_array, contrast_strength)

    st.subheader("3) Results")
    left, right = st.columns(2)
    with left:
        st.markdown("**Original image**")
        st.image(original_image, use_container_width=True)
    with right:
        st.markdown("**Assisted image**")
        st.image(to_image(assisted_array), use_container_width=True)

    st.subheader("4) Deep-learning analysis (stub for project integration)")
    results = run_deep_learning_inference_stub(assisted_array)
    st.json(results)

    output_image = to_image(assisted_array)
    buffer = BytesIO()
    output_image.save(buffer, format="PNG")
    st.download_button(
        label="Download assisted image",
        data=buffer.getvalue(),
        file_name="assisted_image.png",
        mime="image/png",
    )

    st.info(
        "Next step for your project: replace `run_deep_learning_inference_stub` with a trained "
        "deep-learning model for color-blind scene understanding or object cues."
    )
else:
    st.warning("Please upload an image or capture one from the camera to start.")
