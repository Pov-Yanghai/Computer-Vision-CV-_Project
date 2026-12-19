from __future__ import annotations

import hashlib
import io
import sys
import time
from pathlib import Path

import streamlit as st
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from netra_ocr_baseline.config import MODEL_REVISION
from netra_ocr_baseline.inference.netra_model import load_netra_model


st.set_page_config(
    page_title="Netra-OCR | Khmer Line Recognition",
    page_icon="📝",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def get_netra_model():
    return load_netra_model()


st.title("Netra-OCR · Khmer Line Recognition")
st.caption(
    "Zero-shot inference with the official pretrained Netra-OCR model. "
    "Upload one cropped text line; this interface does not train or fine-tune."
)

with st.sidebar:
    st.header("Model")
    st.success("Official Netra-OCR · blockwise decoder")
    st.write(f"Model revision: `{MODEL_REVISION[:12]}`")
    st.write("Preprocessing: grayscale, 48 px high, aspect ratio preserved.")
    st.info(
        "The first inference downloads the pinned model files from Hugging Face. "
        "After caching, inference runs locally on CPU."
    )

uploaded_file = st.file_uploader(
    "Choose a handwritten line image",
    type=["png", "jpg", "jpeg", "tif", "tiff", "bmp", "webp"],
    help="For best results, upload a single text-line crop rather than a full page.",
)

if uploaded_file is None:
    st.info("Upload a line image to begin.")
    st.stop()

image_bytes = uploaded_file.getvalue()
image_key = hashlib.sha256(image_bytes).hexdigest()
try:
    with Image.open(io.BytesIO(image_bytes)) as source_image:
        image = ImageOps.exif_transpose(source_image).convert("RGB")
        image.load()
except OSError as error:
    st.error(f"Could not read the uploaded image: {error}")
    st.stop()

if st.session_state.get("image_key") != image_key:
    st.session_state["image_key"] = image_key
    st.session_state.pop("prediction", None)
    st.session_state.pop("inference_ms", None)
    st.session_state.pop("model_name", None)

preview, result_column = st.columns([1, 1])
with preview:
    st.subheader("Input line")
    st.image(image, use_container_width=True)
    st.caption(f"{image.width} × {image.height} px · {uploaded_file.name}")

with result_column:
    st.subheader("Recognition")
    if st.button("Recognize text", type="primary", use_container_width=True):
        with st.spinner("Loading the verified checkpoint and recognizing the line..."):
            try:
                model, model_info = get_netra_model()
            except RuntimeError as error:
                st.error(str(error))
                st.stop()
            started = time.perf_counter()
            result = model(image)
            elapsed_ms = (time.perf_counter() - started) * 1000
        st.session_state["prediction"] = result.text
        st.session_state["inference_ms"] = elapsed_ms
        st.session_state["model_name"] = model_info["loaded_model"]

    prediction = st.session_state.get("prediction")
    if prediction is not None:
        st.text_area(
            "Predicted text",
            value=prediction,
            height=180,
            key=f"prediction-{image_key[:12]}",
        )
        st.metric(
            "Recognition time",
            f"{st.session_state['inference_ms']:.1f} ms",
        )
        st.caption(
            f"{st.session_state['model_name']} · Official postprocessing applied"
        )
        st.download_button(
            "Download prediction",
            data=prediction,
            file_name=f"{Path(uploaded_file.name).stem}_netra.txt",
            mime="text/plain",
        )
    else:
        st.write("The recognized text will appear here.")

st.caption(
    "This demo displays a prediction only; it does not calculate accuracy without "
    "a reference transcription."
)
