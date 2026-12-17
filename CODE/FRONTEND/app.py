"""
app.py
------
NeuroDetect AI — Parkinson's Disease Detection Clinical Dashboard

Inference pipeline is PRESERVED exactly:
  - preprocess_image  : 224×224 RGB, /255, expand_dims
  - preprocess_gait   : whitespace-split floats, SEQ_LEN=1024, z-normalise, expand_dims
  - image model       : runs on /CPU:0 (Metal GPU incompatibility)
  - gait model        : gait_model.predict()
  - fusion            : meta_model.predict_proba([[p_img, p_gait]])[0, 1]
  - confidence        : abs(p_final - 0.5) * 2

Custom layers (PositionalEncoding, LayerScale) and the H5 weight loader
(_build_h5_index, _candidate_keys, _load_h5_weights) are unchanged.
"""

from __future__ import annotations

import logging
import re
import pickle
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image

# ── Local helpers ─────────────────────────────────────────────────────────────
from components import (
    inject_global_css,
    page_header,
    render_disclaimer,
    render_sidebar_header,
    render_login_page,
    metric_card_probability,
    metric_card_confidence,
    render_result_summary,
    info_card,
    render_architecture_diagram,
    render_image_viewer,
    banner,
    icon,
)
from visualizations import (
    plot_gait_signal,
    render_fusion_diagram,
    plot_probability_gauge,
    plot_modality_comparison,
    empty_state,
)
from validators       import validate_image, validate_gait
from report_generator import generate_pdf_report, is_reportlab_available

logging.basicConfig(level=logging.WARNING)
logger = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR         = Path(__file__).resolve().parent
IMAGE_MODEL_PATH = BASE_DIR / "Image_Model.keras"
GAIT_MODEL_PATH  = BASE_DIR / "Gait_Model.keras"
META_MODEL_PATH  = BASE_DIR / "meta_fusion_logreg.pkl"
APP_VERSION      = "2.1.0"

# ═════════════════════════════════════════════════════════════════════════════
# PAGE CONFIG  (must be the first Streamlit call)
# ═════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="NeuroDetect AI — Parkinson's Detection",
    page_icon="https://api.iconify.design/lucide/brain.svg",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_global_css()

# ── TensorFlow / Keras ────────────────────────────────────────────────────────
try:
    import h5py
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
except ImportError:
    banner(
        "TensorFlow / Keras is not installed in this Python environment. "
        "Activate the project virtual environment and relaunch Streamlit: "
        "<code>source .venv/bin/activate &amp;&amp; streamlit run app.py</code>",
        "error",
        "Environment error",
    )
    st.stop()


# ═════════════════════════════════════════════════════════════════════════════
# CUSTOM LAYERS  (unchanged from original)
# ═════════════════════════════════════════════════════════════════════════════
class PositionalEncoding(layers.Layer):
    def call(self, x):
        seq_len = tf.shape(x)[1]
        dim     = x.shape[-1]
        pos     = tf.cast(tf.range(seq_len)[:, tf.newaxis], tf.float32)
        i       = tf.cast(tf.range(dim)[tf.newaxis, :], tf.float32)
        angle_rates = 1 / tf.pow(
            10000.0, (2 * tf.floor(i / 2)) / tf.cast(dim, tf.float32)
        )
        angle_rads = pos * angle_rates
        sines      = tf.sin(angle_rads[:, 0::2])
        cosines    = tf.cos(angle_rads[:, 1::2])
        return x + tf.concat([sines, cosines], axis=-1)


class LayerScale(layers.Layer):
    def __init__(self, projection_dim=None, init_values=1e-6, **kwargs):
        super().__init__(**kwargs)
        self.projection_dim = projection_dim
        self.init_values    = init_values

    def build(self, input_shape):
        dim = self.projection_dim or input_shape[-1]
        self.gamma = self.add_weight(
            name="gamma",
            shape=(dim,),
            initializer=tf.keras.initializers.Constant(self.init_values),
            trainable=True,
        )

    def call(self, x):
        return x * self.gamma


# ═════════════════════════════════════════════════════════════════════════════
# H5 WEIGHT LOADER  (unchanged)
# ═════════════════════════════════════════════════════════════════════════════
def _build_h5_index(h5_path: str) -> dict:
    idx = {}
    with h5py.File(h5_path, "r") as f:
        def _collect(fullpath, obj):
            if isinstance(obj, h5py.Dataset):
                idx[fullpath.replace(":0", "").lower()] = np.array(obj)
        f["model_weights"].visititems(_collect)
    return idx


def _candidate_keys(vpath: str) -> list:
    if "seed_generator" in vpath:
        return []
    vl    = vpath.lower()
    parts = vl.split("/")
    cands = {vl}
    if len(parts) >= 2:
        cands.add("convnext_base/" + "/".join(parts[-2:]))
        if parts[0] == parts[1]:
            cands.add("/".join([parts[0]] + parts[2:]))
        if len(parts) == 2:
            cands.add(f"{parts[0]}/{parts[0]}/{parts[1]}")
        last = parts[-1]
        if re.match(r"^variable(_\d+)?$", last):
            stripped = re.sub(r"_\d+$", "", last)
            cands.add("/".join(parts[:-1] + [stripped]))
            cands.add("convnext_base/" + "/".join(parts[-2:-1] + [stripped]))
        if "multi_head_attention" in parts[0]:
            cands.add(f"{parts[0]}/{vl}")
    return list(cands)


def _load_h5_weights(model, h5_path: str) -> None:
    idx = _build_h5_index(h5_path)
    loaded = skipped = errors = 0
    for var in model.variables:
        cands = _candidate_keys(var.path)
        if not cands:
            skipped += 1
            continue
        for key in cands:
            if key in idx:
                val = idx[key]
                if var.shape == val.shape:
                    var.assign(val)
                    loaded += 1
                else:
                    errors += 1
                break
        else:
            errors += 1
    if errors:
        raise RuntimeError(
            f"Weight loading incomplete for {h5_path}: "
            f"{loaded} loaded, {errors} errors, {skipped} skipped."
        )


# ═════════════════════════════════════════════════════════════════════════════
# MODEL BUILDERS  (unchanged)
# ═════════════════════════════════════════════════════════════════════════════
def _build_gait_model() -> keras.Model:
    inp   = keras.Input(shape=(1024, 1), name="input_3")
    x     = layers.Conv1D(64, 7, padding="same", activation="relu", name="conv1d")(inp)
    x     = layers.MaxPooling1D(2, name="max_pooling1d")(x)
    x     = layers.Conv1D(128, 5, padding="same", activation="relu", name="conv1d_1")(x)
    skip1 = layers.MaxPooling1D(2, name="max_pooling1d_1")(x)
    attn  = layers.MultiHeadAttention(
        num_heads=4, key_dim=128, value_dim=128,
        attention_axes=[1], name="multi_head_attention_3"
    )(skip1, skip1)
    attn  = layers.Dropout(0.1, name="dropout_7")(attn)
    x     = skip1 + attn
    x     = layers.LayerNormalization(axis=2, epsilon=1e-6, name="layer_normalization_7")(x)
    skip2 = x
    x     = layers.Dense(256, activation="relu", name="dense_8")(x)
    x     = layers.Dense(128, name="dense_9")(x)
    x     = layers.Dropout(0.1, name="dropout_8")(x)
    x     = skip2 + x
    x     = layers.LayerNormalization(axis=2, epsilon=1e-6, name="layer_normalization_8")(x)
    x     = layers.GlobalAveragePooling1D(name="global_average_pooling1d_1")(x)
    x     = layers.Dense(256, activation="relu", name="dense_10")(x)
    x     = layers.Dropout(0.3, name="dropout_9")(x)
    out   = layers.Dense(1, activation="sigmoid", name="dense_11")(x)
    return keras.Model(inp, out, name="Gait_1D_CNN_Transformer")


def _build_image_model() -> keras.Model:
    backbone = keras.applications.ConvNeXtBase(
        include_top=False, weights=None, input_shape=(224, 224, 3)
    )
    inp = keras.Input(shape=(224, 224, 3), name="input_2")
    x   = backbone(inp)
    x   = layers.Reshape((-1, 1024), name="reshape")(x)
    x   = PositionalEncoding(name="positional_encoding")(x)

    def _transformer_block(x, attn_n, drop_n, ln_n, d1_n, d2_n, drop2_n, ln2_n):
        s    = x
        attn = layers.MultiHeadAttention(
            num_heads=8, key_dim=1024, value_dim=1024,
            attention_axes=[1], name=attn_n
        )(x, x)
        attn = layers.Dropout(0.2, name=drop_n)(attn)
        x    = s + attn
        x    = layers.LayerNormalization(axis=2, epsilon=1e-6, name=ln_n)(x)
        s2   = x
        x    = layers.Dense(1024, activation="relu", name=d1_n)(x)
        x    = layers.Dense(1024, name=d2_n)(x)
        x    = layers.Dropout(0.2, name=drop2_n)(x)
        x    = s2 + x
        return layers.LayerNormalization(axis=2, epsilon=1e-6, name=ln2_n)(x)

    x = _transformer_block(x,
        "multi_head_attention",   "dropout",   "layer_normalization_1",
        "dense",   "dense_1",   "dropout_1",   "layer_normalization_2")
    x = _transformer_block(x,
        "multi_head_attention_1", "dropout_2", "layer_normalization_3",
        "dense_2", "dense_3", "dropout_3", "layer_normalization_4")
    x = _transformer_block(x,
        "multi_head_attention_2", "dropout_4", "layer_normalization_5",
        "dense_4", "dense_5", "dropout_5", "layer_normalization_6")

    x   = layers.GlobalAveragePooling1D(name="global_average_pooling1d")(x)
    x   = layers.Dense(512, activation="relu", name="dense_6")(x)
    x   = layers.Dropout(0.3, name="dropout_6")(x)
    out = layers.Dense(1, activation="sigmoid", name="dense_7")(x)
    return keras.Model(inp, out, name="Image_ViT_Model")


# ═════════════════════════════════════════════════════════════════════════════
# MODEL LOADING  (cached)
# ═════════════════════════════════════════════════════════════════════════════
@st.cache_resource(show_spinner="Loading AI models — this may take a minute…")
def load_models():
    for p in (IMAGE_MODEL_PATH, GAIT_MODEL_PATH, META_MODEL_PATH):
        if not p.exists():
            raise FileNotFoundError(
                f"Required model file not found: {p}\n"
                f"BASE_DIR = {BASE_DIR}\n"
                "Ensure all model files are present in the FRONTEND directory."
            )
    gait_model = _build_gait_model()
    _load_h5_weights(gait_model, str(GAIT_MODEL_PATH))

    with tf.device("/CPU:0"):
        image_model = _build_image_model()
        _load_h5_weights(image_model, str(IMAGE_MODEL_PATH))

    with open(str(META_MODEL_PATH), "rb") as f:
        meta_model = pickle.load(f)

    return image_model, gait_model, meta_model


# ═════════════════════════════════════════════════════════════════════════════
# PREPROCESSING  (unchanged)
# ═════════════════════════════════════════════════════════════════════════════
IMG_SIZE = (224, 224)
SEQ_LEN  = 1024


def preprocess_image(uploaded_file) -> np.ndarray:
    uploaded_file.seek(0)
    img = Image.open(uploaded_file).convert("RGB")
    img = img.resize(IMG_SIZE)
    arr = np.array(img) / 255.0
    return np.expand_dims(arr, axis=0).astype(np.float32)


def preprocess_gait(uploaded_file) -> np.ndarray:
    uploaded_file.seek(0)
    text = uploaded_file.read().decode("utf-8")
    vals = np.array(text.split(), dtype=np.float32)
    vals = vals[:SEQ_LEN]
    if len(vals) < SEQ_LEN:
        vals = np.pad(vals, (0, SEQ_LEN - len(vals)))
    vals = (vals - vals.mean()) / (vals.std() + 1e-6)
    return np.expand_dims(vals, axis=(0, -1))


# ═════════════════════════════════════════════════════════════════════════════
# SESSION STATE
# ═════════════════════════════════════════════════════════════════════════════
_DEFAULTS: dict = {
    "logged_in":       False,
    "current_page":    "Overview",
    "results":         None,
    "img_rotation":    0,
    "img_zoom":        1.0,
    "last_img_name":   None,
    "last_img_size":   None,
    "last_gait_name":  None,
    "last_gait_size":  None,
    "report_img_name":  None,
    "report_gait_name": None,
}
for _k, _v in _DEFAULTS.items():
    if _k not in st.session_state:
        st.session_state[_k] = _v


# ═════════════════════════════════════════════════════════════════════════════
# INFERENCE
# ═════════════════════════════════════════════════════════════════════════════
def run_inference(image_file, gait_file) -> dict | None:
    image_model, gait_model, meta_model = load_models()
    p_img  = None
    p_gait = None
    errors = []

    if image_file is not None:
        try:
            img_input = preprocess_image(image_file)
            with tf.device("/CPU:0"):
                p_img = float(image_model(img_input, training=False).numpy()[0, 0])
        except Exception as exc:
            logger.error("Image inference failed: %s", exc)
            errors.append(f"Handwriting inference failed: {exc}")

    if gait_file is not None:
        try:
            gait_input = preprocess_gait(gait_file)
            p_gait = float(gait_model.predict(gait_input, verbose=0)[0, 0])
        except Exception as exc:
            logger.error("Gait inference failed: %s", exc)
            errors.append(f"Gait inference failed: {exc}")

    if p_img is None and p_gait is None:
        for e in errors:
            banner(e, "error", "Inference error")
        return None

    if p_img is not None and p_gait is not None:
        try:
            X_fuse  = np.array([[p_img, p_gait]])
            p_final = float(meta_model.predict_proba(X_fuse)[0, 1])
            source  = "Multimodal Fusion"
        except Exception as exc:
            logger.error("Fusion failed: %s", exc)
            errors.append(f"Fusion step failed: {exc}")
            p_final = p_img if p_img is not None else p_gait
            source  = "Handwriting Model Only (fusion error)"
    elif p_img is not None:
        p_final = p_img
        source  = "Handwriting Model Only"
    else:
        p_final = p_gait
        source  = "Gait Model Only"

    for e in errors:
        banner(e, "warning", "Non-fatal error")

    diagnosis  = "Parkinson's Disease" if p_final >= 0.5 else "Healthy"
    confidence = abs(p_final - 0.5) * 2

    return {
        "p_img":      p_img,
        "p_gait":     p_gait,
        "p_final":    p_final,
        "diagnosis":  diagnosis,
        "confidence": confidence,
        "source":     source,
    }


# ═════════════════════════════════════════════════════════════════════════════
# PAGE: LOGIN
# ═════════════════════════════════════════════════════════════════════════════
def login_page() -> None:
    username, password, login_clicked = render_login_page()
    if login_clicked:
        if username == "admin" and password == "123":
            st.session_state.logged_in    = True
            st.session_state.current_page = "Overview"
            st.rerun()
        else:
            banner("Invalid credentials. Please check your username and password.",
                   "error", "Sign-in failed")


# ═════════════════════════════════════════════════════════════════════════════
# PAGE: OVERVIEW
# ═════════════════════════════════════════════════════════════════════════════
def overview_page() -> None:
    page_header(
        "Parkinson's Disease Detection",
        "Multimodal AI Clinical Decision-Support System",
    )
    render_disclaimer()
    st.markdown("<div class='cd-divider'></div>", unsafe_allow_html=True)

    # ── Three feature cards ───────────────────────────────────────────────────
    c1, c2, c3 = st.columns(3)
    with c1:
        info_card(
            "Handwriting Analysis",
            "Handwriting is a well-established biomarker of Parkinson's disease. "
            "The system accepts PNG or JPEG images, resizes to 224×224&nbsp;px, "
            "and passes them through a ConvNeXtBase backbone followed by three "
            "Transformer blocks. Output: sigmoid probability in [0,&nbsp;1].",
            "pen_line",
        )
    with c2:
        info_card(
            "Gait Analysis",
            "Gait irregularities are a hallmark of Parkinson's motor impairment. "
            "The system accepts VGRF data as a whitespace-delimited text file. "
            "Values are z-normalised, padded or truncated to 1,024 samples, "
            "and processed by a 1D CNN + Transformer. Output: sigmoid probability.",
            "footprints",
        )
    with c3:
        info_card(
            "Multimodal Fusion",
            "When both modalities are available, the two scalar probabilities are "
            "fed to a trained Logistic Regression meta-classifier. Its output is "
            "the final fused probability. Single-modality assessments use the "
            "individual model output directly without fusion.",
            "git_merge",
        )

    st.markdown("<div class='cd-divider'></div>", unsafe_allow_html=True)
    render_architecture_diagram()
    st.markdown("<div class='cd-divider'></div>", unsafe_allow_html=True)

    # ── Workflow steps ────────────────────────────────────────────────────────
    st.markdown(
        "<h3 style='color:var(--c-navy);margin:0 0 .875rem 0;'>How It Works</h3>",
        unsafe_allow_html=True,
    )

    _steps = [
        ("upload",       "1",  "Upload Data",
         "Upload a handwriting image, a gait VGRF text file, or both."),
        ("activity",     "2",  "Preprocess",
         "Images are resized and normalised. Gait signals are z-scored and padded."),
        ("brain",        "3",  "Model Inference",
         "Each model processes its input and produces an independent probability."),
        ("git_merge",    "4",  "Fusion & Decision",
         "The meta-classifier combines both scores to produce the final prediction."),
        ("file_text",    "5",  "Review & Report",
         "Explore results, review the fusion diagram, and download a PDF report."),
    ]

    step_cols = st.columns(len(_steps))
    for col, (ico_name, num, label, desc) in zip(step_cols, _steps):
        with col:
            ico_html = icon(ico_name, 20, "var(--c-blue)")
            st.markdown(
                f"""
<div class="cd-card" style="text-align:center;padding:1.125rem .875rem;min-height:9rem;">
  <div style="display:inline-flex;align-items:center;justify-content:center;
              width:2.25rem;height:2.25rem;border-radius:50%;
              background:var(--c-info-bg);border:1px solid var(--c-info-border);
              margin-bottom:.625rem;">
    {ico_html}
  </div>
  <div style="font-size:.65rem;font-weight:700;color:var(--c-text-secondary);
              letter-spacing:.06em;text-transform:uppercase;margin-bottom:.2rem;">
    Step {num}
  </div>
  <div style="font-weight:600;color:var(--c-navy);font-size:var(--text-sm);
              margin-bottom:.35rem;">{label}</div>
  <div style="font-size:var(--text-xs);color:var(--c-text-secondary);
              line-height:1.5;">{desc}</div>
</div>""",
                unsafe_allow_html=True,
            )

    st.markdown("<div class='cd-divider'></div>", unsafe_allow_html=True)

    # ── Intended use ──────────────────────────────────────────────────────────
    steth_ico = icon("stethoscope", 16, "var(--c-teal)",
                     style="vertical-align:middle;margin-right:.4rem;")
    st.markdown(
        f"""
<div class="cd-card" style="border-left:4px solid var(--c-teal);">
  <div style="font-weight:600;color:var(--c-navy);margin-bottom:.4rem;
              display:flex;align-items:center;">
    {steth_ico}Intended Use
  </div>
  <div style="font-size:var(--text-sm);line-height:1.75;color:var(--c-text);">
    This system is designed to function as a
    <strong>clinical decision-support tool</strong> for academic research and
    neurological studies. It is not intended to replace clinical examination or
    professional medical judgment. It can assist researchers and clinicians by
    providing a quantitative, reproducible, data-driven assessment to complement
    conventional diagnostic procedures.
  </div>
</div>""",
        unsafe_allow_html=True,
    )


# ═════════════════════════════════════════════════════════════════════════════
# PAGE: NEW ASSESSMENT
# ═════════════════════════════════════════════════════════════════════════════
def assessment_page() -> None:
    page_header(
        "New Assessment",
        "Upload handwriting and/or gait data, then run the analysis.",
    )

    # ── Upload section ────────────────────────────────────────────────────────
    _section_heading("1 — Upload Input Data", "upload")

    col_img, col_gait = st.columns(2, gap="large")

    with col_img:
        pen_ico = icon("pen_line", 15, "var(--c-blue)",
                       style="vertical-align:middle;margin-right:.3rem;")
        # Heading card — self-contained, no Streamlit widget inside the HTML.
        # Opening a <div> in one st.markdown() call and closing it in another
        # is unreliable in Streamlit because each call renders in its own
        # isolated iframe slot; the closing tag is never merged with the
        # opening one, which produces broken markup around the uploader.
        st.markdown(
            f"""
<div class="cd-card" style="margin-bottom:.5rem;padding-bottom:.5rem;">
  <div style="font-size:var(--text-xs);font-weight:600;letter-spacing:.07em;
              text-transform:uppercase;color:var(--c-blue);margin-bottom:.25rem;">
    {pen_ico}Handwriting Image
  </div>
  <div style="font-size:var(--text-xs);color:var(--c-text-secondary);">
    Accepted: PNG, JPG, JPEG &nbsp;&middot;&nbsp; Max 20 MB
  </div>
</div>""",
            unsafe_allow_html=True,
        )
        image_file = st.file_uploader(
            "Upload handwriting image",
            type=["png", "jpg", "jpeg"],
            key="uploader_image",
            label_visibility="collapsed",
        )

    with col_gait:
        foot_ico = icon("footprints", 15, "var(--c-teal)",
                        style="vertical-align:middle;margin-right:.3rem;")
        st.markdown(
            f"""
<div class="cd-card" style="margin-bottom:.5rem;padding-bottom:.5rem;">
  <div style="font-size:var(--text-xs);font-weight:600;letter-spacing:.07em;
              text-transform:uppercase;color:var(--c-teal);margin-bottom:.25rem;">
    {foot_ico}Gait Data File
  </div>
  <div style="font-size:var(--text-xs);color:var(--c-text-secondary);">
    Accepted: TXT (whitespace-delimited numbers) &nbsp;&middot;&nbsp; Max 50 MB
  </div>
</div>""",
            unsafe_allow_html=True,
        )
        gait_file = st.file_uploader(
            "Upload gait data file",
            type=["txt"],
            key="uploader_gait",
            label_visibility="collapsed",
        )

    # ── Validation ────────────────────────────────────────────────────────────
    img_valid  = True
    gait_valid = True

    if image_file is not None:
        v = validate_image(image_file)
        for w in v.warnings:
            banner(w, "warning")
        if not v.valid:
            for e in v.errors:
                banner(e, "error", "Handwriting upload error")
            img_valid = False
        else:
            w  = v.info.get("width",  "?")
            h  = v.info.get("height", "?")
            kb = v.info.get("file_size_kb", "?")
            banner(
                f"{image_file.name} — {w}&times;{h}&nbsp;px, {kb}&nbsp;KB",
                "success", "Handwriting image accepted",
            )

    if gait_file is not None:
        v = validate_gait(gait_file)
        for w in v.warnings:
            banner(w, "warning")
        if not v.valid:
            for e in v.errors:
                banner(e, "error", "Gait file error")
            gait_valid = False
        else:
            n  = v.info.get("value_count", "?")
            kb = v.info.get("file_size_kb", "?")
            banner(
                f"{gait_file.name} — {n:,}&nbsp;values, {kb}&nbsp;KB",
                "success", "Gait file accepted",
            )
            if v.info.get("sequence_note"):
                banner(v.info["sequence_note"], "info")

    if image_file is None and gait_file is None:
        banner(
            "Upload at least one input file above. "
            "You can upload both for a multimodal assessment.",
            "info",
        )

    # ── Modality status cards ─────────────────────────────────────────────────
    if image_file is not None or gait_file is not None:
        st.markdown("<div class='cd-divider'></div>", unsafe_allow_html=True)
        _section_heading("2 — Selected Modalities", "layers")

        mc1, mc2, mc3 = st.columns(3)
        with mc1:
            _modality_status_card(
                "Handwriting", "pen_line",
                available=bool(image_file and img_valid),
                failed=bool(image_file and not img_valid),
            )
        with mc2:
            _modality_status_card(
                "Gait Signal", "footprints",
                available=bool(gait_file and gait_valid),
                failed=bool(gait_file and not gait_valid),
            )
        with mc3:
            both = (image_file and img_valid) and (gait_file and gait_valid)
            mode_label = "Multimodal Fusion" if both else "Single Modality"
            mode_color = "#5B21B6" if both else "var(--c-text-secondary)"
            mode_ico   = icon("git_merge" if both else "activity", 15, mode_color,
                              style="vertical-align:middle;margin-right:.3rem;")
            st.markdown(
                f"""
<div class="cd-card">
  <div style="font-size:var(--text-xs);font-weight:600;color:var(--c-text-secondary);
              text-transform:uppercase;letter-spacing:.07em;margin-bottom:.3rem;">
    Mode
  </div>
  <div style="font-size:var(--text-sm);font-weight:600;color:{mode_color};
              display:flex;align-items:center;">
    {mode_ico}{mode_label}
  </div>
</div>""",
                unsafe_allow_html=True,
            )

    # ── Run Analysis ──────────────────────────────────────────────────────────
    st.markdown("<div class='cd-divider'></div>", unsafe_allow_html=True)

    can_run = (
        (image_file is not None and img_valid) or
        (gait_file  is not None and gait_valid)
    )

    run_ico = icon("activity", 16, "#FFFFFF",
                   style="vertical-align:middle;margin-right:.4rem;")

    if not can_run:
        st.button("Run Analysis", disabled=True)
    else:
        if st.button(f"Run Analysis", type="primary"):
            img_id  = (image_file.name, image_file.size) if image_file  else None
            gait_id = (gait_file.name,  gait_file.size)  if gait_file   else None
            cached_img  = (st.session_state.last_img_name,  st.session_state.last_img_size)
            cached_gait = (st.session_state.last_gait_name, st.session_state.last_gait_size)
            files_changed = (img_id != cached_img) or (gait_id != cached_gait)

            if files_changed or st.session_state.results is None:
                with st.spinner("Running analysis — please wait…"):
                    results = run_inference(
                        image_file if (image_file and img_valid)  else None,
                        gait_file  if (gait_file  and gait_valid) else None,
                    )
                if results is not None:
                    st.session_state.results         = results
                    st.session_state.last_img_name   = image_file.name  if image_file  else None
                    st.session_state.last_img_size   = image_file.size  if image_file  else None
                    st.session_state.last_gait_name  = gait_file.name   if gait_file   else None
                    st.session_state.last_gait_size  = gait_file.size   if gait_file   else None
                    st.session_state.report_img_name  = image_file.name if image_file  else None
                    st.session_state.report_gait_name = gait_file.name  if gait_file   else None
                    banner("Analysis complete. Results are shown below.", "success")
                else:
                    banner(
                        "Analysis did not produce a result. "
                        "Check that the uploaded files are valid and try again.",
                        "error", "Analysis failed",
                    )
            else:
                banner(
                    "Showing cached results for the same files. "
                    "Re-upload to run a new analysis.",
                    "info",
                )

    # ── Results ───────────────────────────────────────────────────────────────
    results = st.session_state.results
    if results is None:
        return

    st.markdown("<div class='cd-divider'></div>", unsafe_allow_html=True)
    _section_heading("3 — Assessment Results", "chart_combined")

    render_result_summary(
        diagnosis  = results["diagnosis"],
        p_final    = results["p_final"],
        confidence = results["confidence"],
        source     = results["source"],
    )

    # Probability cards
    card_cols = st.columns(2)
    card_idx  = 0

    if results["p_img"] is not None:
        with card_cols[card_idx % 2]:
            metric_card_probability(
                title="Handwriting Model",
                probability=results["p_img"],
                card_type="image",
                icon_name="pen_line",
                description=(
                    "Sigmoid output of the ConvNeXtBase + Transformer model. "
                    "Estimated probability of Parkinson's from handwriting alone."
                ),
                delay="0s",
            )
        card_idx += 1

    if results["p_gait"] is not None:
        with card_cols[card_idx % 2]:
            metric_card_probability(
                title="Gait Model",
                probability=results["p_gait"],
                card_type="gait",
                icon_name="footprints",
                description=(
                    "Sigmoid output of the 1D CNN + Transformer model. "
                    "Estimated probability of Parkinson's from gait patterns alone."
                ),
                delay="0.1s",
            )
        card_idx += 1

    metric_card_probability(
        title="Final Probability",
        probability=results["p_final"],
        card_type="fusion",
        icon_name="git_merge",
        description=(
            f"Source: {results['source']}. "
            "Probability used for the final class prediction. Decision boundary: 50%."
        ),
        diagnosis=results["diagnosis"],
        delay="0.2s",
    )
    metric_card_confidence(results["confidence"], delay="0.3s")

    # Image viewer
    if image_file is not None and img_valid:
        st.markdown("<div class='cd-divider'></div>", unsafe_allow_html=True)
        _section_heading("Handwriting Image Viewer", "image_icon")

        vc1, vc2, vc3, vc4 = st.columns([1, 1, 2, 1])
        with vc1:
            rotate_ico = icon("rotate_ccw", 14, "var(--c-navy)",
                              style="vertical-align:middle;margin-right:.3rem;")
            if st.button("Rotate Left",  key="rot_left"):
                st.session_state.img_rotation = (st.session_state.img_rotation - 90) % 360
        with vc2:
            if st.button("Rotate Right", key="rot_right"):
                st.session_state.img_rotation = (st.session_state.img_rotation + 90) % 360
        with vc3:
            zoom_val = st.slider(
                "Zoom", 0.5, 3.0, st.session_state.img_zoom,
                step=0.25, key="zoom_slider",
            )
            st.session_state.img_zoom = zoom_val
        with vc4:
            if st.button("Reset View", key="rot_reset"):
                st.session_state.img_rotation = 0
                st.session_state.img_zoom = 1.0

        render_image_viewer(
            image_file,
            rotation=st.session_state.img_rotation,
            zoom=st.session_state.img_zoom,
        )
        st.caption(
            "Display transformations are applied to the preview only. "
            "Original unmodified bytes are always used for model inference."
        )

    # Gait chart
    if gait_file is not None and gait_valid:
        st.markdown("<div class='cd-divider'></div>", unsafe_allow_html=True)
        _section_heading("Gait Signal Explorer", "activity")

        gait_file.seek(0)
        gv = validate_gait(gait_file)
        if gv.valid and "values" in gv.info:
            plot_gait_signal(
                values   = gv.info["values"],
                filename = gait_file.name,
                seq_len  = SEQ_LEN,
            )
        st.caption(
            "Chart shows raw parsed values. "
            "The model receives z-normalised values — "
            "this chart is for visual inspection only."
        )

    st.markdown("<div class='cd-divider'></div>", unsafe_allow_html=True)
    _render_pdf_download(results)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE: MODEL INSIGHTS
# ═════════════════════════════════════════════════════════════════════════════
def insights_page() -> None:
    page_header(
        "Model Insights",
        "Detailed view of each model's output for the current assessment.",
    )

    results = st.session_state.results
    if results is None:
        empty_state(
            "No assessment results yet",
            "Go to the New Assessment page, upload input files, and click "
            "Run Analysis. Results will appear here.",
            "flask",
        )
        return

    # ── Probability comparison ─────────────────────────────────────────────
    _section_heading("Probability Comparison", "bar_chart")
    plot_modality_comparison(
        p_img   = results.get("p_img"),
        p_gait  = results.get("p_gait"),
        p_final = results.get("p_final"),
    )

    st.markdown("<div class='cd-divider'></div>", unsafe_allow_html=True)

    # ── Individual model outputs ───────────────────────────────────────────
    _section_heading("Individual Model Outputs", "chart_combined")

    gauge_data = []
    if results["p_img"]  is not None:
        gauge_data.append(("Handwriting Model", results["p_img"],  "#2563EB"))
    if results["p_gait"] is not None:
        gauge_data.append(("Gait Model",        results["p_gait"], "#0F766E"))
    gauge_data.append(    ("Final Probability",  results["p_final"], "#172554"))

    # Render gauges — use rows of up to 3 to avoid overly narrow columns
    for row_start in range(0, len(gauge_data), 3):
        row = gauge_data[row_start:row_start + 3]
        gauge_cols = st.columns(len(row))
        for col, (title, prob, color) in zip(gauge_cols, row):
            with col:
                plot_probability_gauge(prob, title, color)

    st.markdown("<div class='cd-divider'></div>", unsafe_allow_html=True)

    # ── Fusion pipeline ────────────────────────────────────────────────────
    _section_heading("Fusion Pipeline", "git_merge")
    render_fusion_diagram(
        p_img   = results.get("p_img"),
        p_gait  = results.get("p_gait"),
        p_final = results.get("p_final"),
        source  = results["source"],
    )

    st.markdown("<div class='cd-divider'></div>", unsafe_allow_html=True)

    # ── Output values table ────────────────────────────────────────────────
    _section_heading("Output Values", "file_text")

    import pandas as pd
    rows = []
    if results["p_img"]  is not None:
        rows.append(["Handwriting Model",  f"{results['p_img']:.6f}",
                     f"{results['p_img']*100:.2f}%",
                     "ConvNeXtBase + Transformer (sigmoid)"])
    if results["p_gait"] is not None:
        rows.append(["Gait Model",         f"{results['p_gait']:.6f}",
                     f"{results['p_gait']*100:.2f}%",
                     "1D CNN + Transformer (sigmoid)"])
    rows.append(["Final Probability",  f"{results['p_final']:.6f}",
                 f"{results['p_final']*100:.2f}%", results["source"]])
    rows.append(["Model Confidence",   f"{results['confidence']:.6f}",
                 f"{results['confidence']*100:.2f}%", "abs(p_final − 0.5) × 2"])

    df = pd.DataFrame(
        rows, columns=["Component", "Raw Value", "Percentage", "Description"]
    )
    st.dataframe(df, use_container_width=True, hide_index=True)

    st.markdown("<div class='cd-divider'></div>", unsafe_allow_html=True)
    _render_pdf_download(results)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE: REPORTS
# ═════════════════════════════════════════════════════════════════════════════
def reports_page() -> None:
    page_header(
        "Assessment Report",
        "Download a PDF report containing the current assessment outputs.",
    )

    results = st.session_state.results
    if results is None:
        empty_state(
            "No assessment results yet",
            "Run an analysis on the New Assessment page first. "
            "The report will be generated from the actual inference outputs.",
            "file_text",
        )
        return

    # ── Summary recap ──────────────────────────────────────────────────────
    _section_heading("Current Assessment Summary", "chart_combined")
    render_result_summary(
        diagnosis  = results["diagnosis"],
        p_final    = results["p_final"],
        confidence = results["confidence"],
        source     = results["source"],
    )
    render_fusion_diagram(
        p_img   = results.get("p_img"),
        p_gait  = results.get("p_gait"),
        p_final = results.get("p_final"),
        source  = results["source"],
    )

    st.markdown("<div class='cd-divider'></div>", unsafe_allow_html=True)

    # ── Report contents ────────────────────────────────────────────────────
    _section_heading("Report Contents", "file_text")

    check_ico = icon("circle_check", 14, "var(--c-teal)",
                     style="vertical-align:middle;margin-right:.4rem;")
    items = [
        "Application title and version",
        "Unique assessment identifier (no patient data)",
        "Assessment date and time",
        "Input modalities used and uploaded filenames",
        "Handwriting model probability (if available)",
        "Gait model probability (if available)",
        "Final fused probability and predicted class",
        "Model confidence value",
        "Decision source (fusion / single modality)",
        "System architecture description",
        "Notes on missing modalities",
        "Clinical disclaimer",
    ]
    items_html = "".join(
        f'<div style="padding:.25rem 0;font-size:var(--text-sm);color:var(--c-text);">'
        f'{check_ico}{item}</div>'
        for item in items
    )
    st.markdown(
        f'<div class="cd-card">{items_html}</div>',
        unsafe_allow_html=True,
    )

    st.markdown("<div class='cd-divider'></div>", unsafe_allow_html=True)
    _render_pdf_download(results, show_heading=True)


# ═════════════════════════════════════════════════════════════════════════════
# PAGE: ABOUT THE MODELS
# ═════════════════════════════════════════════════════════════════════════════
def about_page() -> None:
    page_header(
        "About the Models",
        "Architecture details for the handwriting, gait, and fusion components.",
    )

    render_architecture_diagram()
    st.markdown("<div class='cd-divider'></div>", unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs([
        "  Handwriting Model  ",
        "  Gait Model  ",
        "  Fusion Classifier  ",
    ])

    with tab1:
        st.markdown(
            """
<div class="cd-card">
<h4 style="color:var(--c-navy);margin-top:0;">ConvNeXtBase + Vision Transformer</h4>
<p style="font-size:var(--text-sm);line-height:1.8;color:var(--c-text);">
The handwriting model uses a <strong>ConvNeXtBase</strong> backbone as its feature
extractor, producing a 7&times;7&times;1024 feature map from a 224&times;224 RGB input.
</p>
<p style="font-size:var(--text-sm);line-height:1.8;color:var(--c-text);">
The spatial grid is flattened into <strong>49 patch tokens</strong> of dimension 1024.
A <strong>Positional Encoding</strong> is added, then the sequence is processed by
<strong>three Transformer blocks</strong>:
</p>
<ul style="font-size:var(--text-sm);line-height:2;color:var(--c-text);padding-left:1.25rem;">
  <li>Multi-Head Self-Attention (8 heads, key/value dim 1024)</li>
  <li>Dropout (0.2) + residual connection + LayerNorm</li>
  <li>Feed-forward network (Dense 1024 ReLU &rarr; Dense 1024)</li>
  <li>Dropout (0.2) + residual connection + LayerNorm</li>
</ul>
<p style="font-size:var(--text-sm);line-height:1.8;color:var(--c-text);">
Global Average Pooling aggregates the 49 tokens. A Dense(512,&nbsp;ReLU)&nbsp;+
Dropout(0.3) head precedes the final <strong>Dense(1,&nbsp;sigmoid)</strong> output.
</p>
<div class="cd-disclaimer" style="margin-top:.75rem;">
  The model runs on <strong>CPU</strong> to avoid incompatibilities with the
  Metal GPU plugin (grouped convolutions in ConvNeXt are unsupported in
  Keras 3 / TF 2.18 + tensorflow-metal 1.2).
</div>
</div>""",
            unsafe_allow_html=True,
        )

    with tab2:
        st.markdown(
            """
<div class="cd-card">
<h4 style="color:var(--c-navy);margin-top:0;">1D CNN + Transformer</h4>
<p style="font-size:var(--text-sm);line-height:1.8;color:var(--c-text);">
Accepts a <strong>1,024-sample sequential input</strong> (shape 1024&times;1).
Values are z-normalised (zero mean, unit standard deviation) before inference.
</p>
<p style="font-size:var(--text-sm);line-height:1.8;color:var(--c-text);">
<strong>Feature extraction:</strong>
</p>
<ul style="font-size:var(--text-sm);line-height:2;color:var(--c-text);padding-left:1.25rem;">
  <li>Conv1D(64, kernel 7, same, ReLU) &rarr; MaxPooling1D(2)</li>
  <li>Conv1D(128, kernel 5, same, ReLU) &rarr; MaxPooling1D(2) [skip connection]</li>
</ul>
<p style="font-size:var(--text-sm);line-height:1.8;color:var(--c-text);">
<strong>Transformer block:</strong>
</p>
<ul style="font-size:var(--text-sm);line-height:2;color:var(--c-text);padding-left:1.25rem;">
  <li>Multi-Head Self-Attention (4 heads, key/value dim 128)</li>
  <li>Dropout (0.1) + residual connection + LayerNorm</li>
  <li>Feed-forward (Dense 256 ReLU &rarr; Dense 128)</li>
  <li>Dropout (0.1) + residual connection + LayerNorm</li>
</ul>
<p style="font-size:var(--text-sm);line-height:1.8;color:var(--c-text);">
Global Average Pooling &rarr; Dense(256, ReLU) + Dropout(0.3) &rarr;
<strong>Dense(1, sigmoid)</strong>.
</p>
<p style="font-size:var(--text-sm);line-height:1.8;color:var(--c-text);">
<strong>Gait data format:</strong> Whitespace-delimited numbers.
The PhysioNet dataset files contain 19 columns per row (time, 8 left-foot VGRF,
8 right-foot VGRF, total left/right). All values are flattened by whitespace splitting.
</p>
</div>""",
            unsafe_allow_html=True,
        )

    with tab3:
        st.markdown(
            """
<div class="cd-card">
<h4 style="color:var(--c-navy);margin-top:0;">Logistic Regression Meta-Classifier</h4>
<p style="font-size:var(--text-sm);line-height:1.8;color:var(--c-text);">
A <strong>trained scikit-learn Logistic Regression</strong> model
(<code>meta_fusion_logreg.pkl</code>) that receives the two scalar probabilities
as its input feature vector.
</p>
<p style="font-size:var(--text-sm);line-height:1.8;color:var(--c-text);">
<strong>Input:</strong> <code>[p_img, p_gait]</code> &rarr;
<code>predict_proba(X)[0,&nbsp;1]</code>
&rarr; final fused Parkinson's probability.
</p>
<p style="font-size:var(--text-sm);line-height:1.8;color:var(--c-text);">
<strong>Single-modality behaviour:</strong> when only one modality is available,
the fusion classifier is bypassed and the individual model's sigmoid output is
used directly.
</p>
<div class="cd-disclaimer" style="margin-top:.75rem;">
  Interpreting logistic regression weights as clinical feature importance requires
  careful calibration analysis beyond the scope of this research prototype.
</div>
</div>""",
            unsafe_allow_html=True,
        )

    st.markdown("<div class='cd-divider'></div>", unsafe_allow_html=True)
    _section_heading("Preprocessing Pipeline", "layers")

    c1, c2 = st.columns(2, gap="large")
    with c1:
        info_card(
            "Image Preprocessing",
            "<ol style='padding-left:1.2rem;line-height:2.1;margin:0;'>"
            "<li>Open with Pillow, convert to RGB</li>"
            "<li>Resize to 224&times;224 pixels (bilinear)</li>"
            "<li>Divide all pixel values by 255.0</li>"
            "<li>Cast to float32</li>"
            "<li>Add batch dimension &rarr; shape (1,&nbsp;224,&nbsp;224,&nbsp;3)</li>"
            "</ol>",
            "pen_line",
        )
    with c2:
        info_card(
            "Gait Preprocessing",
            "<ol style='padding-left:1.2rem;line-height:2.1;margin:0;'>"
            "<li>Read file, decode as UTF-8</li>"
            "<li>Split on whitespace to extract numeric tokens</li>"
            "<li>Truncate to first 1,024 values (if longer)</li>"
            "<li>Zero-pad to 1,024 values (if shorter)</li>"
            "<li>Z-normalise: (x&nbsp;&minus;&nbsp;mean) / (std&nbsp;+&nbsp;1e-6)</li>"
            "<li>Add batch + channel dims &rarr; shape (1,&nbsp;1024,&nbsp;1)</li>"
            "</ol>",
            "footprints",
        )

    render_disclaimer()


# ═════════════════════════════════════════════════════════════════════════════
# PDF DOWNLOAD  (shared helper)
# ═════════════════════════════════════════════════════════════════════════════
def _render_pdf_download(results: dict, show_heading: bool = False) -> None:
    if not is_reportlab_available():
        dl_ico = icon("download", 15, "var(--c-warn-text)",
                      style="vertical-align:middle;margin-right:.35rem;")
        banner(
            f"{dl_ico}ReportLab is not installed — PDF generation is unavailable. "
            "Install it with: <code>pip install reportlab</code>",
            "warning",
            "PDF unavailable",
        )
        return

    if show_heading:
        _section_heading("Download Report", "download")

    try:
        pdf_bytes = generate_pdf_report(
            results         = results,
            image_filename  = st.session_state.get("report_img_name"),
            gait_filename   = st.session_state.get("report_gait_name"),
            app_version     = APP_VERSION,
        )
        dl_ico = icon("download", 16, "#FFFFFF",
                      style="vertical-align:middle;margin-right:.4rem;")
        st.download_button(
            label     = "Download PDF Report",
            data      = pdf_bytes,
            file_name = "neurodetect_assessment.pdf",
            mime      = "application/pdf",
            key       = f"pdf_dl_{results['p_final']:.6f}",
        )
        st.caption(
            "The report contains only actual inference outputs. "
            "No raw signal data, images, or personally identifiable information is included."
        )
    except Exception as exc:
        logger.error("PDF generation error: %s", exc)
        banner(
            f"PDF generation failed: {exc}. "
            "Please try again. If the problem persists, verify that ReportLab is installed.",
            "error",
            "PDF error",
        )


# ═════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ═════════════════════════════════════════════════════════════════════════════
def render_sidebar() -> str:
    render_sidebar_header()

    # Navigation items: (display_label, page_key, icon_name)
    nav_items = [
        ("Overview",         "Overview",       "home"),
        ("New Assessment",   "New Assessment", "flask"),
        ("Model Insights",   "Model Insights", "bar_chart"),
        ("Reports",          "Reports",        "file_text"),
        ("About the Models", "About the Models","info"),
    ]
    labels = [label for label, _, _ in nav_items]
    pages  = {label: key for label, key, _ in nav_items}
    icons  = {label: ico for label, _, ico in nav_items}

    # Last-result badge
    if st.session_state.results is not None:
        r     = st.session_state.results
        is_pk = "parkinson" in r["diagnosis"].lower()
        bg    = "var(--c-error-bg)"   if is_pk else "var(--c-success-bg)"
        clr   = "var(--c-error-text)" if is_pk else "var(--c-success-text)"
        bdr   = "var(--c-error-border)" if is_pk else "var(--c-success-border)"
        status_ico = icon(
            "triangle_alert" if is_pk else "circle_check",
            12, clr,
            style="vertical-align:middle;margin-right:.3rem;",
        )
        st.sidebar.markdown(
            f"<div style='font-size:var(--text-xs);padding:.2rem .6rem;"
            f"border-radius:9999px;display:inline-block;margin-bottom:.75rem;"
            f"background:{bg};color:{clr};border:1px solid {bdr};'>"
            f"{status_ico}{r['diagnosis']}</div>",
            unsafe_allow_html=True,
        )

    selected = st.sidebar.radio(
        "Navigation",
        labels,
        key="nav_radio",
        label_visibility="collapsed",
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        f"<div style='font-size:var(--text-xs);color:var(--c-text-secondary);"
        f"line-height:1.7;'>"
        f"NeuroDetect AI v{APP_VERSION}<br>"
        f"Research prototype &mdash; not for clinical use"
        f"</div>",
        unsafe_allow_html=True,
    )
    st.sidebar.markdown("")

    logout_ico = icon("logout", 14, "var(--c-text-secondary)",
                      style="vertical-align:middle;margin-right:.35rem;")
    if st.sidebar.button("Sign Out", use_container_width=True):
        for k in list(st.session_state.keys()):
            del st.session_state[k]
        st.rerun()

    return pages[selected]


# ═════════════════════════════════════════════════════════════════════════════
# SMALL HELPERS
# ═════════════════════════════════════════════════════════════════════════════
def _section_heading(title: str, icon_name: str) -> None:
    """Render a consistent section heading with an inline SVG icon."""
    ico = icon(icon_name, 17, "var(--c-blue)",
               style="vertical-align:middle;margin-right:.4rem;")
    st.markdown(
        f"<h3 style='color:var(--c-navy);margin:0 0 .75rem 0;"
        f"display:flex;align-items:center;'>{ico}{title}</h3>",
        unsafe_allow_html=True,
    )


def _modality_status_card(
    label:     str,
    icon_name: str,
    available: bool,
    failed:    bool,
) -> None:
    if available:
        clr  = "var(--c-success-text)"
        bg   = "var(--c-success-bg)"
        bdr  = "var(--c-success-border)"
        ico  = icon("circle_check", 14, clr,
                    style="vertical-align:middle;margin-right:.3rem;")
        text = "Available"
    elif failed:
        clr  = "var(--c-warn-text)"
        bg   = "var(--c-warn-bg)"
        bdr  = "var(--c-warn-border)"
        ico  = icon("triangle_alert", 14, clr,
                    style="vertical-align:middle;margin-right:.3rem;")
        text = "Validation failed"
    else:
        clr  = "var(--c-text-secondary)"
        bg   = "var(--c-bg)"
        bdr  = "var(--c-border)"
        ico  = icon("circle_x", 14, clr,
                    style="vertical-align:middle;margin-right:.3rem;")
        text = "Not provided"

    label_ico = icon(icon_name, 14, clr,
                     style="vertical-align:middle;margin-right:.3rem;")
    st.markdown(
        f"""
<div class="cd-card" style="background:{bg};border-color:{bdr};">
  <div style="font-size:var(--text-xs);font-weight:600;color:var(--c-text-secondary);
              text-transform:uppercase;letter-spacing:.07em;margin-bottom:.3rem;">
    {label_ico}{label}
  </div>
  <div style="font-size:var(--text-sm);font-weight:600;color:{clr};">
    {ico}{text}
  </div>
</div>""",
        unsafe_allow_html=True,
    )


# ═════════════════════════════════════════════════════════════════════════════
# MAIN ROUTER
# ═════════════════════════════════════════════════════════════════════════════
if not st.session_state.logged_in:
    login_page()
else:
    page = render_sidebar()
    if page == "Overview":
        overview_page()
    elif page == "New Assessment":
        assessment_page()
    elif page == "Model Insights":
        insights_page()
    elif page == "Reports":
        reports_page()
    elif page == "About the Models":
        about_page()
