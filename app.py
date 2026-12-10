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
MODEL_CHOICES = {
    "Ensemble": {
        "models": None,
        "description": "Combines both model families for the most robust prediction.",
    },
    "ResNet34-HR": {
        "models": ("ResNet34-HR", "ResNet34-HR (seed 2)"),
        "description": "Uses the two trained ResNet34-HR checkpoints together.",
    },
    "DeepLabV3-R50": {
        "models": ("DeepLabV3-R50",),
        "description": "Runs the DeepLabV3 model on its own.",
    },
}
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)

st.set_page_config(page_title="SurfaceGuard AI", page_icon="🔎", layout="wide")
st.markdown(
    """
    <style>
      .block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1280px;}
      [data-testid="stSidebar"] {border-right: 1px solid rgba(128,128,128,.18);}
      .hero-card {
        padding: 1.45rem 1.7rem; border-radius: 18px; margin-bottom: 1.25rem;
        background: linear-gradient(120deg, rgba(37,99,235,.16), rgba(14,165,233,.08));
        border: 1px solid rgba(59,130,246,.22);
      }
      .hero-card h1 {margin: 0 0 .35rem 0; font-size: 2.1rem;}
      .hero-card p {margin: 0; opacity: .82; font-size: 1.02rem;}
      .choice-card {
        padding: 1rem 1.1rem; min-height: 112px; border-radius: 14px;
        background: rgba(128,128,128,.07); border: 1px solid rgba(128,128,128,.16);
      }
      .choice-card strong {font-size: 1.05rem;}
      .choice-card p {margin: .45rem 0 0; opacity: .78; font-size: .92rem;}
      div[data-testid="stMetric"] {background: rgba(128,128,128,.06); padding: .8rem 1rem; border-radius: 12px;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def read_config():
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Missing model config: {CONFIG_PATH}")
    with CONFIG_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_resource(show_spinner="Loading model weights…")
def load_pipeline(model_names: tuple[str, ...]):
    config = read_config()
    selected = [item for item in config["models"] if item["name"] in model_names]
    if not selected:
        raise ValueError(f"No configured checkpoints found for: {model_names}")

    loaded = []
    for item in selected:
        checkpoint_path = ARTIFACT_DIR / item["checkpoint"]
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Missing checkpoint: {checkpoint_path.name}")
        model = build_model(item["name"], num_classes=len(config["classes"]))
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


def run_pipeline(gray: torch.Tensor, loaded_models):
    total = None
    presence_outputs = []
    total_weight = 0.0

    with torch.inference_mode():
        for model, item in loaded_models:
            probs, presence = predict_model(model, gray, tuple(item["input_size"]))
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



def _image_bytes(image: Image.Image) -> bytes:
    from io import BytesIO

    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


with st.sidebar:
    st.header("Analysis setup")
    selected_mode = st.selectbox("Choose a model", list(MODEL_CHOICES), index=0)
    st.caption(MODEL_CHOICES[selected_mode]["description"])
    st.divider()
    st.caption("Choose a model here, then upload an image on the main screen.")

st.markdown(
    """
    <div class="hero-card">
      <h1>SurfaceGuard AI</h1>
      <p>Inspect a surface image and highlight predicted defects with pixel-level masks.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.subheader("Upload a surface image")
st.caption("Choose a PNG, JPG, BMP, or TIFF image. It will be converted to grayscale and resized to 128 × 800 pixels for analysis.")
uploaded = st.file_uploader(
    "Drag an image here or browse files",
    type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
    help="Supported formats: PNG, JPG, BMP, and TIFF.",
    key="surface_image_upload",
)

choice_cols = st.columns(3)
choice_cards = [
    ("Ensemble", "Recommended", "Combines both model families for a robust prediction."),
    ("ResNet34-HR", "Two checkpoints", "Compare predictions from the ResNet model family."),
    ("DeepLabV3-R50", "Single model", "Run the DeepLab model independently."),
]
for col, (name, badge, description) in zip(choice_cols, choice_cards):
    with col:
        st.markdown(
            f'<div class="choice-card"><strong>{name}</strong> · {badge}<p>{description}</p></div>',
            unsafe_allow_html=True,
        )

if uploaded is None:
    st.info("Your selected model is ready. Upload an image above to begin the inspection.")
else:
    try:
        source_image = Image.open(uploaded)
        selection = MODEL_CHOICES[selected_mode]
        config = read_config()
        model_names = selection["models"] or tuple(item["name"] for item in config["models"])
        config, loaded_models = load_pipeline(tuple(model_names))
        image_tensor, gray_image = prepare_image(
            source_image,
            int(config["image_height"]),
            int(config["image_width"]),
        )

        with st.spinner(f"Analyzing with {selected_mode}…"):
            probabilities, presence = run_pipeline(image_tensor, loaded_models)
            masks = post_process(probabilities, config, presence)

        st.subheader("Analysis results")
        total_pixels = int(masks.sum())
        metric_cols = st.columns(3)
        metric_cols[0].metric("Model", selected_mode)
        metric_cols[1].metric("Defect types found", int(masks.any(axis=(1, 2)).sum()))
        metric_cols[2].metric("Predicted defect pixels", f"{total_pixels:,}")
        if selected_mode == "Ensemble":
            st.caption(f"Ensemble validation score: {float(config['selected_score']):.3f}")

        input_col, output_col = st.columns([1, 1.2], gap="large")
        with input_col:
            st.markdown("#### Input")
            st.image(gray_image, use_container_width=True)
        with output_col:
            st.markdown("#### Prediction overlay")
            overlay = make_overlay(gray_image, masks)
            st.image(overlay, use_container_width=True)
            st.download_button(
                "Download overlay",
                data=_image_bytes(Image.fromarray(overlay)),
                file_name="surfaceguard_overlay.png",
                mime="image/png",
                use_container_width=True,
            )

        st.markdown("#### Defect masks")
        mask_columns = st.columns(len(config["classes"]))
        for index, class_name in enumerate(config["classes"]):
            mask = masks[index] * 255
            pixel_count = int(masks[index].sum())
            with mask_columns[index]:
                st.markdown(f"**{class_name.replace('_', ' ').title()}**")
                st.image(mask, clamp=True, use_container_width=True)
                st.caption(f"{pixel_count:,} pixels")

        if not masks.any():
            st.success("No defects passed the selected thresholds for this image.")

    except Exception as exc:
        st.error(f"Could not run inference: {exc}")

with st.expander("Model and preprocessing details"):
    app_config = read_config()
    st.write("Selected pipeline:", selected_mode)
    st.write("Classes:", ", ".join(app_config["classes"]))
        st.write("Preprocessing: grayscale conversion, resize to 128 × 800, ImageNet normalization, and four-way flip averaging.")
