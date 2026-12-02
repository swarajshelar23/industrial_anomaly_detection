from __future__ import annotations

from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

from anomaly_detection import build_heatmap, compute_image_score, compute_reconstruction_error
from anomaly_detection import compute_threshold_from_validation
from config import DATASET_ROOT, IMAGE_SIZE, MODELS_DIR, RANDOM_SEED, THRESHOLD_PERCENTILE
from data_loader import build_category_dataset
from fusion_model import get_best_model_name
from models import load_model_keras
from preprocessing import load_rgb_image, prepare_train_val_split

st.set_page_config(page_title="Industrial Anomaly Detector", layout="wide")

CATEGORY_CHOICES = ["bottle", "cable", "capsule", "hazelnut"]


@st.cache_resource
def load_model_for_prediction(category: str, model_name: str):
    model_path = MODELS_DIR / f"{category}_{model_name}.keras"
    if not model_path.exists():
        raise FileNotFoundError(f"Trained model not found for {category}/{model_name}. Train it first.")
    return load_model_keras(str(model_path))


@st.cache_data
def get_validation_threshold(category: str, model_name: str, threshold_percentile: float) -> float:
    dataset = build_category_dataset(category, DATASET_ROOT)
    if not dataset.train_good:
        raise ValueError(f"No normal training images found for category '{category}'.")

    model = load_model_for_prediction(category, model_name)
    _, validation_paths = prepare_train_val_split(dataset.train_good, seed=RANDOM_SEED)
    if not validation_paths:
        raise ValueError(f"Not enough normal images to create a validation threshold for '{category}'.")

    validation_scores = []
    for path in validation_paths:
        image = load_rgb_image(path, target_size=(IMAGE_SIZE, IMAGE_SIZE)).astype(np.float32)
        reconstructed = model.predict(np.expand_dims(image, axis=0), verbose=0)[0]
        error_map = compute_reconstruction_error(image, reconstructed)
        validation_scores.append(compute_image_score(error_map))

    return compute_threshold_from_validation(validation_scores, percentile=threshold_percentile)


st.title("Industrial Anomaly Detection Demo")
st.write("Upload an image and compare reconstruction-based anomaly scores across models.")

with st.sidebar:
    selected_category = st.selectbox("Product category", CATEGORY_CHOICES)
    selected_model = get_best_model_name(selected_category)
    st.caption(f"Selected specialist: {selected_model}")
    threshold_percentile = st.slider(
        "Normal validation percentile",
        80,
        99,
        int(THRESHOLD_PERCENTILE),
        1,
    )

uploaded_file = st.file_uploader("Upload a product image", type=["png", "jpg", "jpeg", "bmp"])

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE))
        image_array = np.asarray(image, dtype=np.float32) / 255.0
        model = load_model_for_prediction(selected_category, selected_model)
        reconstructed = model.predict(np.expand_dims(image_array, axis=0), verbose=0)[0]
        error_map = compute_reconstruction_error(image_array, reconstructed)
        score = compute_image_score(error_map)
        threshold = get_validation_threshold(selected_category, selected_model, threshold_percentile)
        heatmap = build_heatmap(error_map)

        col1, col2, col3 = st.columns(3)
        col1.image(image_array, caption="Original", use_column_width=True)
        col2.image(reconstructed, caption="Reconstruction", use_column_width=True)
        col3.image(heatmap, caption="Heatmap", use_column_width=True, clamp=True)

        st.write(f"Anomaly score: {score:.6f}")
        st.write(f"Normal validation threshold ({threshold_percentile}th percentile): {threshold:.6f}")
        label = "Anomalous" if score > threshold else "Normal"
        st.success(f"Prediction: {label}")
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
else:
    st.info("Please upload an image to evaluate.")
