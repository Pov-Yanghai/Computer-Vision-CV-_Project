from __future__ import annotations

import hashlib
import html
import io
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.finetuned_khmer_ocr_preprocessing import preprocess_image
from src.evaluation.finetuned_khmer_ocr_metrics import (
    calculate_cer,
    calculate_wer,
    exact_match_accuracy,
)
from src.evaluation.finetuned_khmer_ocr_normalization import normalize_text
from src.models.finetuned_khmer_ocr.config import Config
from src.models.finetuned_khmer_ocr.decoder import greedy_ctc_decode
from src.models.finetuned_khmer_ocr.finetuned_khmer_ocr_model import (
    download_pretrained,
    load_pretrained_crnn,
)
from src.models.finetuned_khmer_ocr.tokenizer import CTCTokenizer
from src.training.finetuned_khmer_ocr_engine import load_checkpoint

CHECKPOINT_DEFAULT = (
    PROJECT_ROOT / "outputs" / "fine_tuning" / "best_khmer_ocr_model.pth"
)
HISTORY_PATH = PROJECT_ROOT / "outputs" / "fine_tuning" / "training_history.csv"
MODEL_CONFIG = Config()
IMAGE_HEIGHT = MODEL_CONFIG.target_height
MIN_WIDTH = MODEL_CONFIG.min_width
MAX_WIDTH = MODEL_CONFIG.max_width
WIDTH_REDUCTION = MODEL_CONFIG.width_reduction

st.set_page_config(
    page_title="Fine-tuned Khmer OCR",
    page_icon="📝",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    :root {
        --ink: #152542;
        --muted: #64748b;
        --line: #e2e8f0;
        --paper: #ffffff;
        --canvas: #f5f7fb;
        --navy: #172f57;
        --indigo: #4f46e5;
        --indigo-soft: #eef2ff;
    }

    html { scroll-behavior: smooth; }
    .stApp { background: var(--canvas); color: var(--ink); }
    .block-container {
        max-width: 1240px;
        padding: 4.25rem 1.5rem 3rem;
    }
    html, body, [class*="css"], button, input, textarea {
        font-family: "Inter", "Noto Sans Khmer", "Khmer OS Siemreap",
                     "Khmer OS", sans-serif;
    }
    h1, h2, h3, h4, p, label { color: var(--ink); }
    h2 { letter-spacing: -0.025em; }
    [id] { scroll-margin-top: 1.5rem; }

    .site-nav {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1.5rem;
        padding: 0.6rem 0.85rem;
        margin: 0 0 1.5rem;
        background: rgba(255,255,255,0.92);
        border: 1px solid var(--line);
        border-radius: 16px;
        box-shadow: 0 8px 24px rgba(21,37,66,0.04);
    }
    .brand {
        display: flex;
        align-items: center;
        gap: 0.75rem;
        color: var(--ink);
        text-decoration: none !important;
        font-weight: 750;
        line-height: 1.25;
    }
    .brand-mark {
        display: grid;
        place-items: center;
        width: 38px;
        height: 38px;
        flex: 0 0 auto;
        border-radius: 12px;
        color: white;
        background: var(--navy);
        font-size: 15px;
        letter-spacing: 0.04em;
    }
    .brand small {
        display: block;
        margin-top: 3px;
        color: var(--muted);
        font-size: 11px;
        font-weight: 500;
    }
    .nav-links {
        display: flex;
        align-items: center;
        gap: clamp(0.7rem, 2vw, 1.6rem);
    }
    .nav-links a {
        color: #475569;
        font-size: 13px;
        font-weight: 600;
        text-decoration: none;
        white-space: nowrap;
        transition: color 160ms ease;
    }
    .nav-links a:hover { color: var(--indigo); }

    .hero-card {
        display: grid;
        grid-template-columns: minmax(0, 1.2fr) minmax(250px, 0.8fr);
        align-items: center;
        gap: 1.5rem;
        padding: clamp(1.25rem, 3vw, 2.25rem);
        margin-bottom: 2.25rem;
        overflow: hidden;
        background: var(--paper);
        border: 1px solid var(--line);
        border-radius: 24px;
        box-shadow: 0 18px 50px rgba(21,37,66,0.06);
    }
    .eyebrow {
        color: var(--indigo);
        font-size: 11px;
        font-weight: 750;
        letter-spacing: 0.13em;
        text-transform: uppercase;
    }
    .hero-title {
        max-width: 680px;
        margin: 0.65rem 0 0.75rem;
        color: var(--navy);
        font-size: clamp(2.2rem, 5vw, 3.55rem);
        font-weight: 780;
        letter-spacing: -0.055em;
        line-height: 1.08;
    }
    .hero-copy {
        max-width: 610px;
        margin: 0;
        color: var(--muted);
        font-size: 1.02rem;
        line-height: 1.8;
    }
    .hero-cta {
        display: inline-flex;
        align-items: center;
        gap: 0.55rem;
        margin-top: 1.6rem;
        padding: 0.85rem 1.1rem;
        border-radius: 10px;
        color: white !important;
        background: var(--navy);
        font-size: 14px;
        font-weight: 700;
        text-decoration: none !important;
        transition: background 160ms ease, transform 160ms ease;
    }
    .hero-cta:hover {
        background: var(--indigo);
        transform: translateY(-1px);
    }
    .pipeline-card {
        padding: 1.5rem;
        background: #f8faff;
        border: 1px solid #e6eaf5;
        border-radius: 18px;
    }
    .pipeline-label {
        color: var(--muted);
        font-size: 11px;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
    }
    .pipeline-steps {
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.5rem;
        margin: 1.4rem 0 1.15rem;
    }
    .pipeline-step {
        display: grid;
        place-items: center;
        width: 100px;
        height: 76px;
        padding: 0.5rem;
        border: 1px solid #dfe5f2;
        border-radius: 16px;
        color: var(--navy);
        background: white;
        text-align: center;
        font-size: 12px;
        font-weight: 700;
    }
    .pipeline-step span {
        display: block;
        color: var(--indigo);
        font-size: 19px;
        line-height: 1.1;
    }
    .pipeline-arrow { color: #94a3b8; font-size: 18px; }
    .pipeline-note {
        margin: 0;
        color: var(--muted);
        font-size: 12px;
        line-height: 1.6;
    }

    .section-kicker {
        margin-bottom: 0.35rem;
        color: var(--indigo);
        font-size: 11px;
        font-weight: 750;
        letter-spacing: 0.13em;
        text-transform: uppercase;
    }
    .section-intro {
        max-width: 700px;
        margin: 0 0 1.35rem;
        color: var(--muted);
        line-height: 1.7;
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        border: 1px solid var(--line);
        border-radius: 16px;
        background: var(--paper);
        box-shadow: 0 8px 22px rgba(21,37,66,0.035);
    }
    .surface-caption {
        margin: 0 0 1rem;
        color: var(--muted);
        font-size: 13px;
        line-height: 1.6;
    }
    .empty-state {
        display: grid;
        place-items: center;
        min-height: 265px;
        padding: 1.5rem;
        border: 1px dashed #cbd5e1;
        border-radius: 14px;
        color: var(--muted);
        background: #f9fbfe;
        text-align: center;
    }
    .empty-state-mark {
        display: grid;
        place-items: center;
        width: 52px;
        height: 52px;
        margin: 0 auto 0.8rem;
        border-radius: 16px;
        color: var(--indigo);
        background: var(--indigo-soft);
        font-size: 21px;
        font-weight: 700;
    }
    .result-label {
        display: flex;
        align-items: center;
        gap: 0.45rem;
        margin: 0.9rem 0 0.5rem;
        color: #475569;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }
    .status-dot {
        width: 8px;
        height: 8px;
        border-radius: 50%;
        background: #16a34a;
    }
    .model-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.85rem;
        margin-top: 1.25rem;
    }
    .model-item {
        min-width: 0;
        padding: 1rem;
        border: 1px solid var(--line);
        border-radius: 12px;
        background: white;
    }
    .model-item small {
        display: block;
        margin-bottom: 0.4rem;
        color: var(--muted);
        font-size: 11px;
        font-weight: 650;
        letter-spacing: 0.05em;
        text-transform: uppercase;
    }
    .model-item strong {
        display: block;
        overflow-wrap: anywhere;
        color: var(--ink);
        font-size: 14px;
        line-height: 1.55;
    }
    .about-card {
        padding: clamp(1.35rem, 3vw, 2.2rem);
        border: 1px solid var(--line);
        border-radius: 18px;
        background: white;
    }
    .about-card p {
        max-width: 900px;
        margin: 0;
        color: #475569;
        font-size: 1rem;
        line-height: 1.9;
    }
    .team-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
        gap: 0.9rem;
    }
    .member-card {
        display: flex;
        align-items: center;
        gap: 0.85rem;
        min-height: 92px;
        padding: 1rem;
        background: white;
        border: 1px solid var(--line);
        border-radius: 15px;
        transition: border-color 160ms ease, box-shadow 160ms ease,
                    transform 160ms ease;
    }
    .member-card:hover {
        transform: translateY(-2px);
        border-color: #c7d2fe;
        box-shadow: 0 10px 24px rgba(79,70,229,0.08);
    }
    .member-avatar {
        display: grid;
        place-items: center;
        width: 44px;
        height: 44px;
        flex: 0 0 auto;
        border-radius: 50%;
        color: #3730a3;
        background: var(--indigo-soft);
        font-size: 13px;
        font-weight: 750;
    }
    .member-name {
        margin: 0;
        color: var(--ink);
        font-size: 13px;
        font-weight: 700;
        line-height: 1.45;
    }
    .site-footer {
        margin-top: 3rem;
        padding: 1.5rem 0 0.5rem;
        border-top: 1px solid var(--line);
        color: var(--muted);
        font-size: 12px;
        line-height: 1.8;
        text-align: center;
    }
    .site-footer strong { color: var(--ink); }

    .stTextArea textarea {
        font-family: "Noto Sans Khmer", "Khmer OS Siemreap",
                     "Khmer OS", sans-serif !important;
        min-height: 130px;
        color: var(--ink) !important;
        font-size: 19px !important;
        line-height: 1.9 !important;
        background: #fff !important;
        border: 1px solid var(--line) !important;
        border-radius: 12px !important;
    }
    [data-testid="stFileUploader"] {
        padding: 0.8rem;
        border: 1px dashed #a5b4fc;
        border-radius: 13px;
        background: #f8faff;
    }
    [data-testid="stDownloadButton"] button,
    .stButton > button {
        min-height: 42px;
        border-radius: 10px;
        font-weight: 650;
        transition: transform 150ms ease, box-shadow 150ms ease;
    }
    .stButton > button:hover,
    [data-testid="stDownloadButton"] button:hover {
        transform: translateY(-1px);
        box-shadow: 0 7px 16px rgba(21,37,66,0.1);
    }
    .stButton > button[kind="primary"] {
        border-color: var(--navy);
        background: var(--navy);
    }
    .stButton > button[kind="primary"]:hover {
        border-color: var(--indigo);
        background: var(--indigo);
    }

    @media (max-width: 760px) {
        .block-container { padding: 4.25rem 0.85rem 2rem; }
        .site-nav {
            align-items: flex-start;
            flex-direction: column;
            gap: 0.75rem;
            margin-bottom: 1rem;
        }
        .nav-links {
            width: 100%;
            gap: 1.1rem;
            overflow-x: auto;
            padding-bottom: 0.25rem;
        }
        .hero-card {
            grid-template-columns: 1fr;
            gap: 1.1rem;
            padding: 1.1rem;
            margin-bottom: 1.5rem;
            border-radius: 18px;
        }
        .hero-title { font-size: clamp(2rem, 10vw, 2.8rem); }
        .model-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
        .pipeline-card { padding: 1rem; }
        .pipeline-step { width: 68px; height: 68px; }
    }
    @media (max-width: 420px) {
        .model-grid { grid-template-columns: 1fr; }
        .pipeline-step { width: 62px; height: 62px; font-size: 11px; }
        .pipeline-step span { font-size: 16px; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_finetuned_model(
    checkpoint_path: str,
    checkpoint_mtime_ns: int,
    device_name: str,
):
    checkpoint_file = Path(checkpoint_path)
    if not checkpoint_file.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_file}")

    device = torch.device(device_name)
    model_dir = download_pretrained(MODEL_CONFIG.model_id)
    model, tokenizer = load_pretrained_crnn(model_dir, device)
    checkpoint = load_checkpoint(
        str(checkpoint_file),
        model,
        tokenizer,
        device,
    )
    if checkpoint_file.stat().st_mtime_ns != checkpoint_mtime_ns:
        raise RuntimeError("The checkpoint changed while it was loading.")

    model.eval()
    return model, tokenizer, checkpoint


def recognize_line(
    model: torch.nn.Module,
    tokenizer: CTCTokenizer,
    image: Image.Image,
    device: torch.device,
) -> tuple[str, float]:
    started = time.perf_counter()
    processed = preprocess_image(
        image,
        target_height=IMAGE_HEIGHT,
        min_width=MIN_WIDTH,
        max_width=MAX_WIDTH,
    )
    image_array = np.asarray(processed, dtype=np.float32) / 255.0
    image_tensor = torch.from_numpy(image_array).unsqueeze(0)

    width = image_tensor.shape[-1]
    padded_width = (
        (width + WIDTH_REDUCTION - 1) // WIDTH_REDUCTION
    ) * WIDTH_REDUCTION
    batch = torch.ones(
        (1, 1, IMAGE_HEIGHT, padded_width),
        dtype=torch.float32,
    )
    batch[0, :, :, :width] = image_tensor

    with torch.inference_mode():
        log_probs = model(batch.to(device))

    input_length = width // WIDTH_REDUCTION
    if log_probs.ndim != 3 or log_probs.shape[1] != 1:
        raise RuntimeError(
            f"Unexpected model output shape: {tuple(log_probs.shape)}"
        )
    if input_length > log_probs.shape[0]:
        raise RuntimeError(
            "The model output is shorter than the image's CTC input length."
        )

    prediction = greedy_ctc_decode(
        log_probs[:input_length, 0].detach().cpu(),
        tokenizer,
    )
    elapsed_ms = (time.perf_counter() - started) * 1000
    return prediction, elapsed_ms


def render_copy_button(text: str, element_id: str) -> None:
    st.components.v1.html(
        f"""
        <button id="{element_id}" type="button"
                data-copy-text="{html.escape(text, quote=True)}"
                style="width:100%;padding:10px 12px;border:1px solid #d8deea;
                       border-radius:9px;background:#fff;color:#152542;
                       font:600 13px Inter,sans-serif;cursor:pointer;">
            Copy recognized text
        </button>
        <script>
        const copyButton = document.getElementById("{element_id}");
        copyButton.addEventListener("click", async () => {{
            const text = copyButton.dataset.copyText;
            try {{
                if (!navigator.clipboard) throw new Error("Clipboard unavailable");
                await navigator.clipboard.writeText(text);
                copyButton.textContent = "Copied";
            }} catch (error) {{
                const temporaryInput = document.createElement("textarea");
                temporaryInput.value = text;
                temporaryInput.style.position = "fixed";
                temporaryInput.style.opacity = "0";
                document.body.appendChild(temporaryInput);
                temporaryInput.select();
                const copied = document.execCommand("copy");
                temporaryInput.remove();
                copyButton.textContent = copied ? "Copied" : "Copy unavailable";
            }}
        }});
        </script>
        """,
        height=48,
        scrolling=False,
    )


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
device_display = (
    torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU"
)

with st.sidebar:
    st.markdown("### Runtime settings")
    st.caption("The interface uses the fine-tuned checkpoint selected below.")
    checkpoint_input = st.text_input(
        "Model checkpoint",
        value=str(CHECKPOINT_DEFAULT),
        help="Path to the saved fine-tuned model checkpoint.",
    )
    checkpoint_path = Path(checkpoint_input).expanduser()
    if not checkpoint_path.is_absolute():
        checkpoint_path = PROJECT_ROOT / checkpoint_path
    st.caption(f"Inference device: {device_display}")
    st.caption(
        "The first inference may download the base architecture from Hugging Face."
    )

if "upload_version" not in st.session_state:
    st.session_state["upload_version"] = 0

st.markdown(
    """
    <div id="home"></div>
    <nav class="site-nav" aria-label="Main navigation">
        <a class="brand" href="#home">
            <span class="brand-mark">KH</span>
            <span>Khmer Handwritten Text Recognition
                <small>Academic project demonstration</small>
            </span>
        </a>
        <div class="nav-links">
            <a href="#home">Home</a>
            <a href="#ocr-testing">OCR Testing</a>
            <a href="#about-project">About Project</a>
            <a href="#team-members">Team Members</a>
        </div>
    </nav>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <section class="hero-card">
        <div>
            <div class="eyebrow">Computer vision research demonstration</div>
            <h1 class="hero-title">Khmer Handwritten Text Recognition</h1>
            <p class="hero-copy">
                An AI-powered system for recognizing handwritten Khmer text
                using deep learning and computer vision.
            </p>
            <a class="hero-cta" href="#ocr-testing">Start testing <span>→</span></a>
        </div>
        <div class="pipeline-card" aria-label="OCR recognition workflow">
            <div class="pipeline-label">Recognition workflow</div>
            <div class="pipeline-steps">
                <div class="pipeline-step"><span>01</span>Line image</div>
                <div class="pipeline-arrow" aria-hidden="true">→</div>
                <div class="pipeline-step"><span>02</span> CRNN + BiLSTM + CTC </div>
                <div class="pipeline-arrow" aria-hidden="true">→</div>
                <div class="pipeline-step"><span>03</span>Khmer text</div>
            </div>
            <p class="pipeline-note">
                Upload a handwritten text-line crop to view a model prediction.
                Full-page line detection is not part of this demo.
            </p>
        </div>
    </section>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div id="ocr-testing"></div>', unsafe_allow_html=True)
st.markdown('<div class="section-kicker">Interactive model demo</div>', unsafe_allow_html=True)
st.header("OCR Testing")
st.markdown(
    '<p class="section-intro">Upload one handwritten Khmer line, preview the image, '
    'and run the fine-tuned model. Your prediction appears separately and can be '
    'copied or downloaded.</p>',
    unsafe_allow_html=True,
)

input_column, result_column = st.columns([1, 1], gap="large")
uploaded_file = None
image = None
image_key = None

with input_column, st.container(border=True):
    st.markdown("### Input image")
    st.markdown(
        '<p class="surface-caption">Drag and drop a PNG, JPG, or JPEG image. '
        'For this model, use a crop containing a single text line.</p>',
        unsafe_allow_html=True,
    )
    uploaded_file = st.file_uploader(
        "Choose a handwritten line image",
        type=["png", "jpg", "jpeg"],
        key=f"line_image_{st.session_state['upload_version']}",
        label_visibility="collapsed",
    )

    if uploaded_file is not None:
        image_bytes = uploaded_file.getvalue()
        try:
            with Image.open(io.BytesIO(image_bytes)) as source_image:
                image = ImageOps.exif_transpose(source_image).convert("RGB")
                image.load()
        except OSError as error:
            st.error(f"Could not read the uploaded image: {error}")

        if image is not None:
            image_key = hashlib.sha256(image_bytes).hexdigest()[:16]
            if st.session_state.get("current_image_key") != image_key:
                st.session_state["current_image_key"] = image_key
                st.session_state.pop(f"recognized_text_{image_key}", None)
                st.session_state.pop(f"inference_ms_{image_key}", None)
                st.session_state.pop(f"reference_text_{image_key}", None)
            st.image(image, use_container_width=True)
            st.caption(
                f"{image.width} × {image.height} px · {uploaded_file.name}"
            )
            if st.button("Remove image", key="remove_uploaded_image"):
                st.session_state["upload_version"] += 1
                st.session_state["current_image_key"] = None
                st.rerun()
    else:
        st.markdown(
            """
            <div class="empty-state">
                <div>
                    <div class="empty-state-mark">↑</div>
                    <strong>Image preview will appear here</strong>
                    <p class="surface-caption">Supported formats: PNG, JPG, JPEG</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with result_column, st.container(border=True):
    st.markdown("### OCR prediction")
    st.markdown(
        '<p class="surface-caption">Recognition output is shown here after '
        'inference. You can edit, copy, or download the transcription.</p>',
        unsafe_allow_html=True,
    )

    if image is None or image_key is None:
        st.markdown(
            """
            <div class="empty-state">
                <div>
                    <div class="empty-state-mark">ក</div>
                    <strong>Prediction is not available yet</strong>
                    <p class="surface-caption">Upload a line image to begin.</p>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        result_key = f"recognized_text_{image_key}"
        timing_key = f"inference_ms_{image_key}"

        if not checkpoint_path.is_file():
            st.error(f"Fine-tuned checkpoint not found: {checkpoint_path}")

        if st.button(
            "Run OCR prediction",
            type="primary",
            use_container_width=True,
            disabled=not checkpoint_path.is_file(),
            key=f"predict_{image_key}",
        ):
            try:
                with st.spinner(
                    "Loading the model and recognizing the handwritten line..."
                ):
                    model, tokenizer, _ = load_finetuned_model(
                        str(checkpoint_path.resolve()),
                        checkpoint_path.stat().st_mtime_ns,
                        str(device),
                    )
                    prediction, elapsed_ms = recognize_line(
                        model,
                        tokenizer,
                        image,
                        device,
                    )
            except (
                FileNotFoundError,
                ImportError,
                OSError,
                RuntimeError,
                ValueError,
            ) as error:
                st.error(f"Could not run the fine-tuned model: {error}")
            else:
                st.session_state[result_key] = prediction
                st.session_state[timing_key] = elapsed_ms

        if result_key in st.session_state:
            st.markdown(
                '<div class="result-label"><span class="status-dot"></span>'
                'Recognized Khmer text</div>',
                unsafe_allow_html=True,
            )
            recognized_text = st.text_area(
                "Prediction output",
                key=result_key,
                height=150,
                label_visibility="collapsed",
            )
            if timing_key in st.session_state:
                st.caption(
                    f"Inference time: {st.session_state[timing_key]:.1f} ms"
                )
            action_columns = st.columns([1, 1])
            with action_columns[0]:
                render_copy_button(recognized_text, f"copy-{image_key}")
            with action_columns[1]:
                st.download_button(
                    "Download TXT",
                    data=recognized_text,
                    file_name=f"{Path(uploaded_file.name).stem}_finetuned.txt",
                    mime="text/plain",
                    use_container_width=True,
                    key=f"download_{image_key}",
                )

            with st.expander("Compare with a reference transcription (optional)"):
                reference = st.text_area(
                    "Reference transcription",
                    key=f"reference_text_{image_key}",
                    height=100,
                )
                if reference.strip():
                    try:
                        _, tokenizer, _ = load_finetuned_model(
                            str(checkpoint_path.resolve()),
                            checkpoint_path.stat().st_mtime_ns,
                            str(device),
                        )
                    except (
                        FileNotFoundError,
                        ImportError,
                        OSError,
                        RuntimeError,
                        ValueError,
                    ) as error:
                        st.error(f"Could not load the model tokenizer: {error}")
                    else:
                        normalized_reference = normalize_text(reference)
                        supported_reference = tokenizer.clean(normalized_reference)
                        normalized_prediction = tokenizer.clean(
                            normalize_text(recognized_text)
                        )
                        if not supported_reference:
                            st.warning(
                                "The reference contains no characters supported "
                                "by this model's vocabulary, so CER/WER cannot "
                                "be calculated."
                            )
                        else:
                            if supported_reference != normalized_reference:
                                st.warning(
                                    "Reference characters outside the model "
                                    "vocabulary were excluded from these metrics."
                                )
                            metric_columns = st.columns(3)
                            metric_columns[0].metric(
                                "CER",
                                f"{calculate_cer([supported_reference], [normalized_prediction]) * 100:.2f}%",
                            )
                            metric_columns[1].metric(
                                "WER",
                                f"{calculate_wer([supported_reference], [normalized_prediction]) * 100:.2f}%",
                            )
                            metric_columns[2].metric(
                                "Exact line match",
                                f"{exact_match_accuracy([supported_reference], [normalized_prediction]) * 100:.1f}%",
                            )

st.markdown('<div id="model-information"></div>', unsafe_allow_html=True)
st.markdown('<div class="section-kicker">Current configuration</div>', unsafe_allow_html=True)
st.header("Model Information")
st.markdown(
    '<p class="section-intro">Configuration and runtime details are read from '
    'the project model config and the current application environment.</p>',
    unsafe_allow_html=True,
)

checkpoint_status = (
    "Available" if checkpoint_path.is_file() else "Not found"
)
model_items = [
    ("Model name", MODEL_CONFIG.model_name),
    ("Architecture", "CRNN + Bidirectional LSTM + CTC"),
    ("Checkpoint", checkpoint_path.name or "Not specified"),
    (
        "Image input",
        f"Grayscale · height {IMAGE_HEIGHT}px · width {MIN_WIDTH}–{MAX_WIDTH}px",
    ),
    ("Recognition task", "Single handwritten Khmer text line"),
    ("Inference device", device_display),
    ("Checkpoint status", checkpoint_status),
]
model_cards = "".join(
    '<div class="model-item"><small>'
    f"{html.escape(label)}"
    "</small><strong>"
    f"{html.escape(str(value))}"
    "</strong></div>"
    for label, value in model_items
)
st.markdown(
    f'<div class="model-grid">{model_cards}</div>',
    unsafe_allow_html=True,
)
st.caption(
    f"Base model architecture source: {MODEL_CONFIG.model_id}. "
    "The checkpoint is loaded only when a prediction is requested."
)

if HISTORY_PATH.is_file():
    history = pd.read_csv(HISTORY_PATH)
    required_history_columns = {
        "epoch",
        "train_loss",
        "val_loss",
        "val_cer",
    }
    if not history.empty and required_history_columns.issubset(history.columns):
        best_index = history["val_cer"].idxmin()
        best_row = history.loc[best_index]
        st.metric(
            "Best recorded validation CER",
            f"{best_row['val_cer'] * 100:.2f}%",
            f"epoch {int(best_row['epoch'])}",
        )
        st.caption("Validation history only; this is not test-set accuracy.")
        if st.checkbox("Show training history charts"):
            history_columns = st.columns(2)
            history_columns[0].line_chart(
                history.set_index("epoch")[["train_loss", "val_loss"]]
            )
            cer_history = history.set_index("epoch")[["val_cer"]] * 100
            cer_history.columns = ["Validation CER (%)"]
            history_columns[1].line_chart(cer_history)
    else:
        st.info("Training history is missing the expected columns.")
else:
    st.info("Training history is not available in the configured output folder.")

st.markdown('<div id="about-project"></div>', unsafe_allow_html=True)
st.markdown('<div class="section-kicker">Research context</div>', unsafe_allow_html=True)
st.header("About the Project")
st.markdown(
    """
    <div class="about-card">
        <p>
            Khmer Handwritten Text Recognition is a deep learning-based system
            designed to recognize handwritten Khmer text from image inputs.
            The project explores computer vision and OCR techniques to improve
            the recognition of handwritten Khmer characters and words.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown('<div id="team-members"></div>', unsafe_allow_html=True)
st.markdown('<div class="section-kicker">Project team</div>', unsafe_allow_html=True)
st.header("Team Members")

team_members = [
    "Mao Monioudom",
    "Ly Sreypich",
    "Hay Sopheakpagna",
    "Vorn Sina",
    "Pov Yanghai",
]
team_cards = []
for member_name in team_members:
    initials = "".join(part[0].upper() for part in member_name.split())
    team_cards.append(
        '<article class="member-card">'
        f'<div class="member-avatar">{html.escape(initials)}</div>'
        f'<p class="member-name">{html.escape(member_name)}</p>'
        "</article>"
    )
st.markdown(
    f'<div class="team-grid">{"".join(team_cards)}</div>',
    unsafe_allow_html=True,
)

st.markdown(
    """
    <footer class="site-footer">
        <strong>Khmer Handwritten Text Recognition</strong><br>
        Academic project demonstration · Team: Mao Monioudom, Ly Sreypich,
        Hay Sopheakpagna, Vorn Sina, and Pov Yanghai<br>
        © 2026
    </footer>
    """,
    unsafe_allow_html=True,
)
