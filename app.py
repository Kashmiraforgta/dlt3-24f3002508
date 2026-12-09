from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F
from PIL import Image

from models import build_model


APP_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = APP_DIR / "deployment_artifacts"
CONFIG_PATH = ARTIFACT_DIR / "config.json"
COLORS = [
    (239, 68, 68),
    (34, 197, 94),
    (59, 130, 246),
    (250, 204, 21),
]
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

st.set_page_config(page_title="SurfaceGuard AI", page_icon="🔎", layout="wide")
st.title("SurfaceGuard AI")
st.write("Upload an industrial surface image to view predicted defect masks.")


@st.cache_data
def read_config():
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Missing model config: {CONFIG_PATH}")

    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource(show_spinner="Loading the selected segmentation models…")
def load_pipeline():
    config = read_config()

    classes = config["classes"]
    loaded = []
    for item in config["models"]:
        checkpoint_path = ARTIFACT_DIR / item["checkpoint"]
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path.name}")

        model = build_model(item["name"], num_classes=len(classes))
        state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.eval()
        loaded.append((model, item))

    return config, loaded


def prepare_image(image: Image.Image, height: int, width: int) -> tuple[torch.Tensor, Image.Image]:
    gray = image.convert("L")
    if gray.size != (width, height):
        gray = gray.resize((width, height), Image.Resampling.BILINEAR)
    pixels = np.asarray(gray, dtype=np.float32).copy() / 255.0
    tensor = torch.from_numpy(pixels).unsqueeze(0).unsqueeze(0)
    return tensor, gray


def forward_native(model, gray: torch.Tensor, size: tuple[int, int]):
    native_size = gray.shape[-2:]
    x = gray.repeat(1, 3, 1, 1)
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    if tuple(size) != tuple(native_size):
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)

    segmentation, presence = model(x)
    segmentation = segmentation.float()
    if tuple(size) != tuple(native_size):
        segmentation = F.interpolate(
            segmentation,
            size=native_size,
            mode="bilinear",
            align_corners=False,
        )
    return segmentation, presence.float() if presence is not None else None


def predict_model(model, gray: torch.Tensor, size: tuple[int, int]):
    flips = ((), (3,), (2,), (2, 3))
    probabilities = None
    presence_probabilities = None

    for dims in flips:
        batch = torch.flip(gray, dims) if dims else gray
        logits, presence_logits = forward_native(model, batch, size)
        probs = torch.sigmoid(logits)
        if dims:
            probs = torch.flip(probs, dims)
        probabilities = probs / len(flips) if probabilities is None else probabilities + probs / len(flips)

        if presence_logits is not None:
            cls_probs = torch.sigmoid(presence_logits)
            presence_probabilities = (
                cls_probs / len(flips)
                if presence_probabilities is None
                else presence_probabilities + cls_probs / len(flips)
            )

    return probabilities, presence_probabilities


def run_ensemble(gray: torch.Tensor, loaded_models):
    total = None
    presence_outputs = []
    total_weight = 0.0

    with torch.inference_mode():
        for model, item in loaded_models:
            probs, presence = predict_model(
                model,
                gray,
                tuple(item["input_size"]),
            )
            weight = float(item["weight"])
            weighted = probs * weight
            total = weighted if total is None else total + weighted
            total_weight += weight
            if presence is not None:
                presence_outputs.append(presence)

        probabilities = total / total_weight
        presence = torch.stack(presence_outputs).mean(0) if presence_outputs else None

    return probabilities, presence


def post_process(probabilities: torch.Tensor, config: dict, presence):
    masks = []
    for index, class_name in enumerate(config["classes"]):
        settings = config["post_processing"][class_name]
        class_probs = probabilities[:, index]
        mask = class_probs > float(settings["thr"])
        keep = mask.flatten(1).sum(1) >= int(settings["min_area"])
        keep = keep & (class_probs.flatten(1).amax(1) >= float(settings["gate"]))

        class_gate = float(settings.get("cls_gate", 0.0))
        if class_gate > 0 and presence is not None:
            keep = keep & (presence[:, index] >= class_gate)

        masks.append(mask & keep.view(-1, 1, 1))

    return torch.stack(masks, dim=1)[0].cpu().numpy().astype(np.uint8)


def make_overlay(gray: Image.Image, masks: np.ndarray) -> np.ndarray:
    base = np.asarray(gray.convert("RGB"), dtype=np.float32)
    color_sum = np.zeros_like(base)
    count = np.zeros(base.shape[:2], dtype=np.float32)

    for index, mask in enumerate(masks):
        color_sum[mask > 0] += np.asarray(COLORS[index], dtype=np.float32)
        count[mask > 0] += 1

    active = count > 0
    if np.any(active):
        blended_color = color_sum[active] / count[active, None]
        base[active] = 0.45 * base[active] + 0.55 * blended_color

    return np.clip(base, 0, 255).astype(np.uint8)


with st.sidebar:
    st.header("Analyze an image")
    uploaded = st.file_uploader(
        "Choose a surface image",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
    )
    st.caption("The model converts the image to grayscale and resizes it to 128 × 800 pixels.")

if uploaded is not None:
    try:
        source_image = Image.open(uploaded)
        config, loaded_models = load_pipeline()
        image_tensor, gray_image = prepare_image(
            source_image,
            int(config["image_height"]),
            int(config["image_width"]),
        )

        with st.spinner("Analyzing the image with the selected ensemble…"):
            probabilities, presence = run_ensemble(image_tensor, loaded_models)
            masks = post_process(probabilities, config, presence)

        st.caption(
            f"Selected pipeline: {config['selected_name']} · "
            f"Validation score: {float(config['selected_score']):.3f}"
        )

        original_col, overlay_col = st.columns(2)
        with original_col:
            st.subheader("Input image")
            st.image(gray_image, use_container_width=True)
        with overlay_col:
            st.subheader("Predicted defects")
            st.image(make_overlay(gray_image, masks), use_container_width=True)

        st.subheader("Masks by defect type")
        mask_columns = st.columns(len(config["classes"]))
        for index, class_name in enumerate(config["classes"]):
            mask = masks[index] * 255
            pixel_count = int(masks[index].sum())
            with mask_columns[index]:
                st.markdown(f"**{class_name}**")
                st.image(mask, clamp=True, use_container_width=True)
                st.caption(f"{pixel_count:,} predicted pixels")

        if not masks.any():
            st.info("No defects passed the selected thresholds for this image.")

    except Exception as exc:
        st.error(f"Could not run inference: {exc}")
else:
    st.info("Upload an image to run the selected model ensemble.")

with st.expander("Model details"):
    if CONFIG_PATH.exists():
        app_config = read_config()
        st.write("Selected pipeline:", app_config["selected_name"])
        st.write("Classes:", ", ".join(app_config["classes"]))
    else:
        st.write("Model artifacts are not present.")
    st.write("The app uses the notebook's grayscale preprocessing, test-time flips, ensemble weights, and tuned post-processing thresholds.")
