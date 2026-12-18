
import sys
import time
import hashlib
import tempfile
from pathlib import Path
from collections import Counter

import streamlit as st
import torch
from PIL import Image

# =========================================================
# 1. PROJECT PATHS AND IMPORTS
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.sar import SAR
from src.models.sar.tokenizer import Tokenizer
from src.data.preprocessing import load_line_image


# =========================================================
# 2. STREAMLIT CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Khmer Handwriting Recognition",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# =========================================================
# 3. PROFESSIONAL CUSTOM CSS
# =========================================================

st.markdown("""
<style>

/* Main application */

.stApp {
    background-color: #F7F9FC;
    color: #172B4D;
}

.block-container {
    max-width: 1250px;
    padding-top: 2rem;
    padding-bottom: 3rem;
}

/* Typography */

html, body, [class*="css"] {
    font-family: "Inter", "Noto Sans Khmer",
                 "Khmer OS Siemreap", "Khmer OS", sans-serif;
}

h1, h2, h3, p, label {
    color: #172B4D;
}

/* Header */

.header-container {
    background: #FFFFFF;
    border: 1px solid #E5EAF2;
    border-radius: 16px;
    padding: 25px 30px;
    margin-bottom: 25px;
}

.header-title {
    font-size: 30px;
    font-weight: 750;
    color: #142B50;
    margin: 0;
}

.header-subtitle {
    font-size: 15px;
    color: #64748B;
    margin-top: 8px;
}

/* Status */

.status-ready {
    display: inline-block;
    background: #EAF7EF;
    color: #16713D;
    padding: 7px 13px;
    border-radius: 20px;
    font-size: 13px;
    font-weight: 600;
}

.status-error {
    display: inline-block;
    background: #FDECEC;
    color: #B42318;
    padding: 7px 13px;
    border-radius: 20px;
    font-size: 13px;
    font-weight: 600;
}

/* Section headings */

.section-heading {
    font-size: 19px;
    font-weight: 700;
    color: #172B4D;
    margin-bottom: 5px;
}

.section-description {
    color: #718096;
    font-size: 13px;
    margin-bottom: 18px;
}

/* Cards */

.workspace-card {
    background: #FFFFFF;
    border: 1px solid #E5EAF2;
    border-radius: 15px;
    padding: 22px;
    min-height: 300px;
}

.information-card {
    background: #FFFFFF;
    border: 1px solid #E5EAF2;
    border-radius: 13px;
    padding: 17px;
    height: 100%;
}

/* Buttons */

.stButton > button {
    border-radius: 9px;
    font-weight: 600;
    min-height: 43px;
}

.stButton > button[kind="primary"] {
    background: #2457A7;
    border: 1px solid #2457A7;
}

.stButton > button[kind="primary"]:hover {
    background: #194783;
    border-color: #194783;
}

/* Text areas - Khmer Unicode support */

.stTextArea textarea {
    font-family: "Noto Sans Khmer",
                 "Khmer OS Siemreap",
                 "Khmer OS",
                 sans-serif !important;
    font-size: 19px !important;
    line-height: 2 !important;
    color: #172B4D !important;
    background: #FFFFFF !important;
    border: 1px solid #DCE4EF !important;
    border-radius: 10px !important;
}

/* Upload area */

[data-testid="stFileUploader"] {
    background: #F9FBFE;
    border: 1px dashed #A9BDD9;
    border-radius: 12px;
    padding: 15px;
}

/* Metrics */

[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E5EAF2;
    border-radius: 12px;
    padding: 15px;
}

/* Divider */

hr {
    border-color: #E5EAF2;
}

/* Footer */

.footer {
    text-align: center;
    color: #8492A6;
    font-size: 12px;
    padding-top: 25px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# 4. DEVICE CONFIGURATION
# =========================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# =========================================================
# 5. SESSION STATE
# =========================================================

if "upload_version" not in st.session_state:
    st.session_state.upload_version = 0

if "editable_result" not in st.session_state:
    st.session_state.editable_result = ""

if "last_image_hash" not in st.session_state:
    st.session_state.last_image_hash = None

if "recognition_time" not in st.session_state:
    st.session_state.recognition_time = None

if "raw_ids" not in st.session_state:
    st.session_state.raw_ids = []

if "attention_shape" not in st.session_state:
    st.session_state.attention_shape = None


def remove_image():
    st.session_state.upload_version += 1
    st.session_state.editable_result = ""
    st.session_state.last_image_hash = None
    st.session_state.recognition_time = None
    st.session_state.raw_ids = []
    st.session_state.attention_shape = None


# =========================================================
# 6. HEADER
# =========================================================

header_left, header_right = st.columns([5, 1])

with header_left:

    st.markdown("""
    <div class="header-container">
        <div class="header-title">
            Khmer Handwriting Recognition
        </div>
        <div class="header-subtitle">
            AI-Powered Khmer Text Recognition
            using the SAR deep learning architecture.
        </div>
    </div>
    """, unsafe_allow_html=True)


# =========================================================
# 7. SIDEBAR MODEL SETTINGS
# =========================================================

with st.sidebar:

    st.title("Model Configuration")

    checkpoint_input = st.text_input(
        "Checkpoint path",
        "outputs/sar/best.pt"
    )

    st.caption(
        "The vocabulary file must be located "
        "in the same directory as the checkpoint."
    )

    st.divider()

    st.write("System Device")

    st.write(str(device))

    if torch.cuda.is_available():
        st.success(torch.cuda.get_device_name(0))
    else:
        st.info("Running on CPU")


checkpoint_path = Path(checkpoint_input)

if not checkpoint_path.is_absolute():
    checkpoint_path = PROJECT_ROOT / checkpoint_path


# =========================================================
# 8. LOAD SAR MODEL
# =========================================================

@st.cache_resource
def load_sar_model(checkpoint_string, device_string):

    checkpoint_file = Path(checkpoint_string)

    if not checkpoint_file.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_file}"
        )

    ck = torch.load(
        checkpoint_file,
        map_location=device_string,
        weights_only=False
    )

    vocab_path = (
        checkpoint_file.parent / "vocabulary.json"
    )

    if not vocab_path.exists():
        raise FileNotFoundError(
            f"Vocabulary not found: {vocab_path}"
        )

    tokenizer = Tokenizer.load(vocab_path)

    model = SAR(
        len(tokenizer.tokens),
        **ck["config"]["model"]
    ).to(device_string)

    model.load_state_dict(ck["model"])
    model.eval()

    return model, tokenizer, ck


model = None
tokenizer = None
checkpoint = None
model_error = None

try:

    model, tokenizer, checkpoint = load_sar_model(
        str(checkpoint_path.resolve()),
        str(device)
    )

except Exception as error:

    model_error = str(error)


# =========================================================
# 9. MODEL STATUS
# =========================================================

st.markdown("### Model Information")

info1, info2, info3, info4 = st.columns(4)

with info1:
    st.markdown(
        '<div class="information-card">'
        '<small>Architecture</small>'
        '<h4>SAR</h4>'
        '<small>Show, Attend and Read</small>'
        '</div>',
        unsafe_allow_html=True
    )

with info2:
    st.markdown(
        '<div class="information-card">'
        '<small>Recognition Task</small>'
        '<h4>Khmer OCR</h4>'
        '<small>Handwritten text recognition</small>'
        '</div>',
        unsafe_allow_html=True
    )

with info3:
    st.markdown(
        '<div class="information-card">'
        '<small>Processing Device</small>'
        f'<h4>{device.type.upper()}</h4>'
        '<small>PyTorch inference</small>'
        '</div>',
        unsafe_allow_html=True
    )

with info4:

    if model is not None:

        st.markdown(
            '<div class="information-card">'
            '<small>Model Status</small>'
            '<h4 style="color:#16713D;">Loaded</h4>'
            '<small>Ready for recognition</small>'
            '</div>',
            unsafe_allow_html=True
        )

    else:

        st.markdown(
            '<div class="information-card">'
            '<small>Model Status</small>'
            '<h4 style="color:#B42318;">Not Loaded</h4>'
            '<small>Check model configuration</small>'
            '</div>',
            unsafe_allow_html=True
        )


if model_error:

    st.error(
        f"Model loading failed: {model_error}"
    )

else:

    st.caption(
        f"Vocabulary size: {len(tokenizer.tokens)}"
        f"  |  Checkpoint epoch: {checkpoint['epoch'] + 1}"
        f"  |  Validation CER: {checkpoint['best_cer']:.4f}"
    )


st.divider()


# =========================================================
# 10. MAIN WORKSPACE
# =========================================================

left_column, right_column = st.columns(
    [1, 1],
    gap="large"
)


# =========================================================
# 11. LEFT COLUMN - IMAGE UPLOAD
# =========================================================

with left_column:

    st.markdown(
        '<div class="section-heading">Image Upload</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">'
        'Upload a handwritten Khmer text-line image.'
        '</div>',
        unsafe_allow_html=True
    )

    uploaded_file = st.file_uploader(
        "Drag and drop your image here",
        type=["png", "jpg", "jpeg"],
        key=f"image_uploader_{st.session_state.upload_version}",
        label_visibility="collapsed"
    )

    if uploaded_file is not None:

        image_bytes = uploaded_file.getvalue()

        image_hash = hashlib.sha256(
            image_bytes
        ).hexdigest()

        # Clear old prediction if a different image is uploaded
        if image_hash != st.session_state.last_image_hash:

            st.session_state.editable_result = ""
            st.session_state.recognition_time = None
            st.session_state.raw_ids = []
            st.session_state.attention_shape = None

            st.session_state.last_image_hash = image_hash

        try:

            image = Image.open(
                uploaded_file
            ).convert("RGB")

            st.image(
                image,
                caption=uploaded_file.name,
                use_container_width=True
            )

            st.caption(
                f"Image dimensions: {image.width} × "
                f"{image.height} pixels"
            )

            remove_col, recognize_col = st.columns(2)

            with remove_col:

                st.button(
                    "Remove Image",
                    use_container_width=True,
                    on_click=remove_image
                )

            with recognize_col:

                recognize_button = st.button(
                    "Recognize Text",
                    type="primary",
                    use_container_width=True,
                    disabled=model is None
                )

            # =========================================
            # 12. ACTUAL SAR INFERENCE
            # =========================================

            if recognize_button:

                try:

                    if model is None:
                        raise RuntimeError(
                            "SAR model is not loaded."
                        )

                    with st.spinner(
                        "Recognizing handwritten Khmer text..."
                    ):

                        # Create a unique temporary image
                        with tempfile.NamedTemporaryFile(
                            suffix=".png",
                            delete=False
                        ) as temp_file:

                            temp_path = Path(temp_file.name)

                        try:

                            image.save(temp_path)

                            image_tensor = load_line_image(
                                temp_path,
                                checkpoint["config"]["data"]["image_height"],
                                checkpoint["config"]["data"]["max_width"]
                            )

                        finally:

                            temp_path.unlink(missing_ok=True)

                        image_tensor = (
                            image_tensor.unsqueeze(0).to(device)
                        )

                        # Accurate CUDA timing
                        if device.type == "cuda":
                            torch.cuda.synchronize()

                        start_time = time.perf_counter()

                        # Existing SAR prediction logic
                        with torch.inference_mode():

                            predicted_ids, attention = model.predict(
                                image_tensor,
                                checkpoint["config"]["model"][
                                    "max_decode_length"
                                ]
                            )

                        if device.type == "cuda":
                            torch.cuda.synchronize()

                        elapsed = (
                            time.perf_counter() - start_time
                        )

                        # Existing tokenizer decoding logic
                        raw_ids = predicted_ids[0].tolist()

                        predicted_text = tokenizer.decode(
                            raw_ids
                        ).strip()

                        # Store actual prediction
                        st.session_state.editable_result = predicted_text

                        st.session_state.recognition_time = elapsed

                        st.session_state.raw_ids = raw_ids

                        st.session_state.attention_shape = tuple(
                            attention.shape
                        )

                    if predicted_text:
                        st.success(
                            "Recognition completed successfully."
                        )
                    else:
                        st.warning(
                            "The model returned an empty prediction."
                        )

                except Exception as error:

                    st.error(
                        f"Recognition failed: {error}"
                    )

        except Exception as error:

            st.error(
                f"Unable to open the uploaded image: {error}"
            )

    else:

        st.info(
            "Upload a PNG, JPG, or JPEG image "
            "to begin recognition."
        )


# =========================================================
# 13. RIGHT COLUMN - RECOGNITION RESULT
# =========================================================

with right_column:

    st.markdown(
        '<div class="section-heading">Recognition Result</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-description">'
        'View and edit the Khmer text predicted by the SAR model.'
        '</div>',
        unsafe_allow_html=True
    )

    # Editable output
    recognized_text = st.text_area(
        "Recognized Khmer Text",
        key="editable_result",
        height=260,
        placeholder=(
            "Recognized Khmer text will appear here..."
        ),
        help="You can edit the recognized text directly."
    )

    # Copy-friendly preview
    st.caption(
        "Use the copy control in the text preview below "
        "to copy the recognized text."
    )

    if recognized_text:

        st.code(
            recognized_text,
            language=None
        )

        download_col, clear_col = st.columns(2)

        with download_col:

            st.download_button(
                "Download TXT",
                data=recognized_text,
                file_name="khmer_recognized_text.txt",
                mime="text/plain; charset=utf-8",
                use_container_width=True
            )

        with clear_col:

            if st.button(
                "Clear Result",
                use_container_width=True
            ):

                st.session_state.editable_result = ""
                st.rerun()

    else:

        st.info(
            "Your recognized text will appear here "
            "after you process an image."
        )


# =========================================================
# 14. RECOGNITION PERFORMANCE
# =========================================================

st.divider()

st.markdown("### Recognition Processing Information")

metric1, metric2, metric3 = st.columns(3)

with metric1:

    if st.session_state.recognition_time is not None:

        st.metric(
            "Processing Time",
            f"{st.session_state.recognition_time:.3f} sec"
        )

    else:

        st.metric(
            "Processing Time",
            "Not processed"
        )

with metric2:

    st.metric(
        "Predicted Token IDs",
        len(st.session_state.raw_ids)
        if st.session_state.raw_ids else 0
    )

with metric3:

    st.metric(
        "Vocabulary Size",
        len(tokenizer.tokens)
        if tokenizer is not None else "N/A"
    )


# =========================================================
# 15. TECHNICAL DIAGNOSTICS
# =========================================================

with st.expander("Technical Diagnostics"):

    if st.session_state.raw_ids:

        raw_ids = st.session_state.raw_ids

        tokens = [
            tokenizer.tokens[i]
            if 0 <= i < len(tokenizer.tokens)
            else "INVALID"
            for i in raw_ids
        ]

        st.write("Raw predicted token IDs")
        st.write(raw_ids)

        st.write("Predicted tokens")
        st.write(tokens)

        st.write("Token distribution")
        st.json(dict(Counter(tokens)))

        st.write("Attention tensor shape")
        st.write(st.session_state.attention_shape)

        st.write("Device")
        st.write(str(device))

    else:

        st.caption(
            "Technical prediction information will appear "
            "after the first recognition."
        )


# =========================================================
# 16. FOOTER
# =========================================================

st.divider()

st.markdown("""
<div class="footer">
    <b>Khmer Handwriting Recognition</b>
    <br>
    AI-Powered Khmer Text Recognition
    <br><br>
    Powered by SAR (Show, Attend and Read) | PyTorch
</div>
""", unsafe_allow_html=True)
